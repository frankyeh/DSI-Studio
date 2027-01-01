#include <string>
#include <cstdlib>
#include <filesystem>
#include "fib_data.hpp"
#include "tracking/region/Regions.h"
#include "libs/dsi/image_model.hpp"
#include "reconstruction/reconstruction_window.h"

/**
 perform reconstruction
 */
extern std::vector<std::string> template_name_list;
int rec(tipl::program_option<tipl::out>& po)
{
    std::string file_name = po.get("source");
    src_data src;
    auto fail = [&]{return tipl::error() << src.error_msg,1;};
    if (!src.load_from_file(file_name.c_str()))
        return fail();
    float max_reso = std::max({src.voxel.vs[0],src.voxel.vs[1],src.voxel.vs[2]});
    {
        tipl::progress prog("reconstruction parameters");
        size_t tid = po.get("template",template_name_list,src.voxel.template_id);
        if(tid != src.voxel.template_id)
            src.set_template_id(tid);
        src.voxel.method_id = uint8_t(po.get("method",int(src.voxel.method_id)));
        src.voxel.dti_ignore_high_b = po.get("dti_ignore_high_b",src.voxel.dti_ignore_high_b);
        src.voxel.other_output = po.get("other_output",src.voxel.other_output);
        if(src.voxel.method_id == 4 or src.voxel.method_id == 7)
        {
            src.voxel.param[0] = po.get("param",src.voxel.param[0]);
            src.voxel.r2_weighted = po.get("r2_weighted",src.voxel.r2_weighted);
            if(src.voxel.method_id == 7)
            {
                src.voxel.reg_param.resolution = po.get("reg_resolution",src.voxel.reg_param.resolution);
                src.voxel.reg_param.speed = po.get("reg_speed",src.voxel.reg_param.speed);
                src.voxel.reg_param.smoothing = po.get("reg_smoothing",src.voxel.reg_param.smoothing);
            }
        }
        if(src.voxel.method_id == 7) // is qsdr
        {
            src.voxel.qsdr_reso = po.get("qsdr_reso",src.voxel.qsdr_reso);
            src.voxel.qsdr_dwi_scheme = po.get("qsdr_dwi_scheme",src.voxel.qsdr_dwi_scheme); // the exported dwi, e.g. o4,o5,o6
        }

    }

    std::filesystem::path output_file;

    {
        if(po.has("save_src") || po.has("save_nii"))
            output_file = po.has("save_src") ? po.get("save_src") : po.get("save_nii");
        else
        {
            if(po.has("output"))
            {
                std::filesystem::path output = po.get("output");
                src.output_file_name = std::filesystem::is_directory(output) ?
                                           output/src.file_name.filename() : output;
            }
            src.check_output_file_name();
            output_file = src.output_file_name;
        }
        if(!po.get("overwrite",0) && std::filesystem::exists(output_file))
            return tipl::out() << "output file exist at " << output_file,0;
    }

    // --bval / --bvec replace the b-values / b-vectors (FSL format), same options as --action=src
    for(auto name : {"bval","bvec"})
        if(po.has(name) && !src.command({std::string("load_")+name,po.get(name)}))
            return fail();

    if(po.has("remove") && !src.command({"remove",po.get("remove")})) // e.g. --remove=1,3:5,8:end or --remove="b>3000"
        return fail();

    if(po.has("cmd"))
        for(const auto& each : tipl::split(po.get("cmd"),'+'))
        {
            auto pos = each.find('=');
            if(!src.command({each.substr(0,pos),
                             pos == std::string::npos ? std::string() : each.substr(pos+1)}))
                return fail();
        }

    {
        tipl::progress prog("pre-processing steps");

        if((po.get("check_btable",0) && !src.command({po.get("check_btable",0) == 1 ?
                    "check_btable" : "check_btable2"})))
            return fail();
        if((po.has("rev_pe") && !src.command({"topup_eddy",po.get("rev_pe")})))
            return fail();


        if((po.get("volume_correction",0) && !src.command({"orientation_correction"})) ||
           (po.get("motion_correction",0) && !src.command({"motion_correction"})))
            return fail();

        if(po.has("mask"))
        {
            std::string mask_file = po.get("mask");
            src.apply_mask = true;
            if(mask_file == "1")
            {
                tipl::out() << "mask covering entire image volume";
                src.voxel.mask = 1;
                src.apply_mask = false;
            }
            else
                if(mask_file == "unet")
                {
                    if(!src.command({"mask_from_unet"}))
                        return fail();
                }
                else
                    if(mask_file == "template")
                    {
                        if(!src.command({"mask_from_template"}))
                            return fail();
                    }
                    else
                        if(mask_file == "bam")
                        {
                            if(!src.command({"mask_default"}))
                                return fail();
                        }
                        else
                        {
                            if(!(tipl::io::gz_nifti(po.get("mask"),std::ios::in) >> src.voxel.mask
                                  >>[](const std::string& e){tipl::error() << e;}))
                                return 1;
                            if(src.voxel.mask.shape() != src.voxel.dim)
                                return tipl::error() << "The mask dimension is different. terminating...",1;
                        }
        }

        if(!tipl::contains(src.voxel.report,"bias field") &&
            po.get("bias_field_correction",src.voxel.method_id == 1/*DTI*/ ? 0 : 1) &&
            !src.correct_bias_field())
            return fail();


        // handle resolution, make isotropic
        if(po.has("align_acpc"))
        {
            if(!src.command({"align_acpc",std::to_string(po.get("align_acpc",std::min<float>(2.0f,max_reso)))}))
                return fail();
        }
        else
            if(po.has("rotate_to") || po.has("align_to"))
            {
                std::string file_name = po.has("rotate_to") ? po.get("rotate_to"):po.get("align_to");
                tipl::image<3,unsigned char> I;
                tipl::vector<3> vs;
                if(!(tipl::io::gz_nifti(file_name,std::ios::in)
                     >> vs >> I
                     >> [&](const std::string& e){tipl::error() << e;}))
                    return 1;

                if(po.has("rotate_to"))
                    tipl::out() << "running rigid body transformation";
                else
                    tipl::out() << "running affine transformation";
                tipl::filter::gaussian(I);
                tipl::filter::gaussian(src.dwi);
                src.rotate(I.shape(),vs,
                           tipl::reg::linear<tipl::out>(tipl::reg::make_list(I),vs,tipl::reg::make_list(src.dwi),src.voxel.vs,
                                  {po.has("rotate_to") ? tipl::reg::rigid_body : tipl::reg::affine}));
                src.voxel.report += " The diffusion images were rotated to the space of " + std::filesystem::path(file_name).filename().u8string() + ".";
            }
            else
            if(src.voxel.method_id != 7) // resample to isotropic is redundant for QSDR, which use qsdr_reso
            {
                // resample to isotropic if (1) users specify make_isotropic, or (2) is human scan, and not just save sz
                if((!po.has("save_src") && src.is_human_data) || po.has("make_isotropic"))
                {
                    float default_iso = max_reso;
                    if(src.voxel.vs[2] > src.voxel.vs[0]*1.25f && src.is_human_data)
                        default_iso = (src.voxel.vs[0] >= 1.5f ? 2.0f : (src.voxel.vs[0] >= 1.0f ? 1.5f : 1.0f));
                    if((default_iso = po.get("make_isotropic",default_iso)) > 0.0f &&
                        !src.command({"resample",std::to_string(default_iso)}))
                        return fail();
                }
            }
    }

    // an unmasked dataset becomes masked (--apply_mask or --save_src) only with a U-Net mask
    if((po.has("apply_mask") || po.has("save_src")) && !src.apply_mask && !po.has("mask"))
    {
        if(!src.command({"mask_from_unet"}))
            return fail();
        src.apply_mask = true;
    }

    if(po.has("intro") && !src.load_intro(po.get("intro")))
        return fail();

    if(po.has("save_src") || po.has("save_nii"))
        return src.save_to_file(output_file) ? 0 : fail();

    if(po.has("reg"))
    {
        auto file_list = tipl::split(po.get("reg"),',');
        if(file_list.size() != 2)
            return tipl::error() << "invalid reg setting",1;
        if(!src.add_other_image("reg",file_list[0]))
            return fail();
        tipl::out() << "other modality template: " << (src.voxel.other_modality_template = file_list[1]);
    }
    if(po.has("other_image"))
        for(const auto& each : po.get_files("other_image"))
            if(!src.command({"add_other_image",each.u8string()}))
                return fail();
    if (!src.reconstruction())
        return fail();
    if(po.get("export_r",0) && src.voxel.R2 != 0.0f)
        std::ofstream(file_name + ".r" + std::to_string(int(src.voxel.R2*100)));
    return 0;
}
