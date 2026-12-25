#include <QFileInfo>
#include <QDir>
#include <QInputDialog>
#include <QDateTime>
#include <QImage>
#include <QProcess>
#include <QApplication>
#include <QStandardPaths>
#include "image_model.hpp"
#include "odf_process.hpp"
#include "dti_process.hpp"
#include "fib_data.hpp"
#include "dwi_header.hpp"
#include "tracking/region/Regions.h"
#include "cmd/img.hpp"
#include <filesystem>
#include <functional>
#include <future>
#include <charconv>
#include <numeric>

bool load_4d_nii(const std::filesystem::path& file_name,std::vector<std::shared_ptr<DwiHeader> >& dwi_files,
                 bool search_bvalbvec,bool must_have_bval_bvec,std::string& error_msg);

void sort_dwi(std::vector<std::shared_ptr<DwiHeader> >& dwi_files)
{
    std::sort(dwi_files.begin(),dwi_files.end(),[&](const std::shared_ptr<DwiHeader>& lhs,const std::shared_ptr<DwiHeader>& rhs)
    {
        return *lhs < *rhs;
    });
    for(int i = int(dwi_files.size())-1;i >= 1;--i)
        if(dwi_files[i]->bvalue == dwi_files[i-1]->bvalue &&
           dwi_files[i]->bvec == dwi_files[i-1]->bvec)
        {
            dwi_files[i-1]->image += dwi_files[i]->image;
            dwi_files[i-1]->image *= 0.5f;
            dwi_files.erase(dwi_files.begin()+i);
        }
}




void src_data::draw_mask(tipl::color_image& buffer,int position)
{
    const size_t dwi_sz = dwi.size();
    if (!dwi_sz)
        return;

    auto slice = dwi.slice_at(uint32_t(position));
    auto mask_slice = voxel.mask.slice_at(uint32_t(position));

    const int dwi_w = dwi.width();
    const int dwi_h = dwi.height();

    tipl::color_image buffer2(tipl::shape<2>(uint32_t(dwi_w) * 2, uint32_t(dwi_h)));
    tipl::draw(slice, buffer2, tipl::vector<2,int>());
    buffer.resize(slice.shape());

    for (size_t index = 0,sz = buffer.size(); index < sz; ++index)
    {
        unsigned char value = slice[index];
        if (mask_slice[index])
            buffer[index] = tipl::rgb(uint8_t(255), value, value);
        else
            buffer[index] = tipl::rgb(value, value, value);
    }

    tipl::draw(buffer, buffer2, tipl::vector<2,int>(dwi_w, 0));
    buffer2.swap(buffer);
}
void src_data::update_dwi_sum(void)
{
    if(src_dwi_data.empty())
        return;

    tipl::image<3> dwi_sum(voxel.dim);
    tipl::par_for(dwi_sum.size(), [&](size_t i)
    {
        for(size_t j = 0,data_sz = src_dwi_data.size(); j < data_sz; ++j)
            dwi_sum[i] += src_dwi_data[j][i];
    });
    tipl::segmentation::normalize_otsu_median(dwi_sum,255.99f);
    dwi = dwi_sum;
}
void src_data::update_mask(void)
{
    tipl::progress prog("update mask from dwi sum");
    prog.run(3,[&](auto& p)
    {
        tipl::segmentation::otsu(dwi,voxel.mask,1,0);
        if(dwi.depth() >= 300)
            return true;
        ++p;
        tipl::morphology::smoothing(voxel.mask);
        tipl::morphology::smoothing(voxel.mask);
        tipl::morphology::smoothing(voxel.mask);
        tipl::morphology::defragment(voxel.mask);
        tipl::morphology::smoothing(voxel.mask);
        tipl::morphology::defragment(voxel.mask);
        tipl::morphology::fit(voxel.mask,dwi);
        tipl::morphology::dilation(voxel.mask);
        tipl::morphology::smoothing(voxel.mask);
        tipl::morphology::fit(voxel.mask,dwi);
        tipl::morphology::dilation(voxel.mask);
        tipl::morphology::smoothing(voxel.mask);
        tipl::morphology::fit(voxel.mask,dwi);
        tipl::morphology::dilation(voxel.mask);
        tipl::morphology::fit(voxel.mask,dwi);
        tipl::morphology::fit(voxel.mask,dwi);
        tipl::morphology::fit(voxel.mask,dwi);
        tipl::morphology::fill_holes_by_slice(voxel.mask);
        tipl::morphology::defragment(voxel.mask);
        ++p;
        if(!mask_from_bam()) // the Otsu mask is kept without a b0 or shell
            tipl::warning() << error_msg << "; using the DWI-sum mask";
        return true;
    });
}
extern std::vector<std::filesystem::path> t2w_template_list,iso_template_list;
bool src_data::warp_b0_to_image(tipl::reg::mm_reg<tipl::out>& r)
{
    tipl::progress prog("registering images");
    std::vector<tipl::image<3> > b0;
    if(!read_b0(b0))
        return false;
    r.I[1] = tipl::reg::subject_image_pre(tipl::image<3>(dwi));
    r.I[0] = std::filesystem::exists(t2w_template_list[voxel.template_id]) ? tipl::reg::subject_image_pre(std::move(b0[0])) : r.I[1];
    r.I[2] = voxel.mask;
    tipl::morphology::dilation(r.I[2]);
    r.modality_names = {"b0/dwi","dwi sum","mask"};
    r.IR = voxel.trans_to_mni;
    r.Ivs = voxel.vs;
    r.Is = r.I[0].shape();
    r.match_resolution(true);
    if(!prog.run(1,[&](auto&)
    {
        r.linear_reg(tipl::prog_aborted);
        if(r.linear_param.reg_type == tipl::reg::rigid_body)
        {
            tipl::image<3> mask(r.J[2]);
            tipl::filter::mean(mask);
            tipl::filter::mean(mask);
            tipl::filter::mean(mask);
            tipl::normalize(mask);
            r.It[0] *= mask;
        }
        if(r.r[0] < r.r[1]) // sum_dwi correlates better
        {
            tipl::out() << "use sum of dwi for nonlinear registration";
            r.J[0].swap(r.J[1]);
            r.I[0].swap(r.I[1]);
        }
        r.nonlinear_reg(tipl::prog_aborted);
        return true;
    }))
        return false;
    r.to_I_space(dwi.shape(),voxel.trans_to_mni);
    return true;
}
bool src_data::warp_to_template(tipl::reg::mm_reg<tipl::out>& r)
{
    if(!r.load_template<tipl::io::gz_nifti>(0,std::filesystem::exists(t2w_template_list[voxel.template_id]) ?
                          t2w_template_list[voxel.template_id] : iso_template_list[voxel.template_id]) ||
       !r.load_template<tipl::io::gz_nifti>(1,iso_template_list[voxel.template_id]))
    {
        error_msg = "cannot load iso or t2w template images";
        return false;
    }
    // remove skull from t2w
    tipl::preserve(r.It[0].begin(),r.It[0].end(),r.It[1].begin());
    return warp_b0_to_image(r);
}
bool src_data::mask_from_template(void)
{
    tipl::progress prog("generate mask from template");
    tipl::reg::mm_reg<tipl::out> r;
    if(!warp_to_template(r))
        return false;

    voxel.mask = r.apply_warping<false,tipl::interpolation::linear>(r.It[1]) > 0.0f;
    for(size_t i = 0;i < 4;++i)
        tipl::morphology::smoothing(voxel.mask);
    return true;
}
extern std::vector<std::vector<std::string> > unet_http;
bool download_unet_model(tipl::ml3d::tissue_seg& unet,const std::string& name);
bool src_data::mask_from_unet(tipl::image<3> b0)
{
    tipl::progress p("generating a mask using unet",true);
    if(b0.empty())
    {
        std::vector<tipl::image<3> > b0s;
        if(!read_b0(b0s))
            return false;
        b0.swap(b0s[0]);
    }
    tipl::filter::gaussian(b0);
    if(voxel.template_id >= unet_http.size())
        return error_msg = "no U-Net model for the current template",false;
    // the template's own species tissue model, e.g. human_tissue, rhesus_tissue, mouse_tissue
    const auto& models = unet_http[voxel.template_id];
    auto model = std::find_if(models.begin(),models.end(),[](const auto& each){return tipl::ends_with(each,"_tissue.nz");});
    tipl::ml3d::tissue_seg unet;
    if(model == models.end())
        return error_msg = "no tissue U-Net model for the current template",false;
    if(!download_unet_model(unet,std::filesystem::path(*model).stem().u8string()) || !unet.forward(std::move(b0),voxel.vs))
        return error_msg = unet.error_msg,false;
    tipl::image<3,unsigned char> mask = unet.data.fg_prob > 0.5f;
    if(mask.shape() != voxel.dim || tipl::max_value(mask) == 0)
        return error_msg = "U-Net did not produce a valid mask",false;
    voxel.mask = mask;
    return true;
}


bool estimate_bias_field(const tipl::image<3>& I,tipl::image<3>& log_bias_field,const tipl::vector<3>& vs);
bool src_data::correct_distortion_by_t1w(const std::string& t1w_filename,float target_resolution)
{
    std::string msg = " Susceptibility distortion was corrected by nonlinearly warping an inverted b0 image to the T1-weighted image.";
    tipl::progress p("distortion correction using t1w image",true);
    bool debug_t1w = false;
    auto native_dim = voxel.dim;
    auto native_R = voxel.trans_to_mni;

    // pseudo-T1 b0 and dwi mask on the target grid
    tipl::image<3> b0;
    tipl::image<3,unsigned char> target_mask(voxel.mask);
    auto target_vs = voxel.vs;
    auto target_R = native_R;
    {
        std::vector<tipl::image<3> > b0s;
        if(!read_b0(b0s))
            return false;
        tipl::out() << "generate pseudo-T1 from masked b0";
        b0.swap(b0s[0]);
        b0 *= voxel.mask;
        tipl::segmentation::normalize_otsu_median(b0);
        tipl::upper_threshold(b0,1.0f);
        if(!tipl::equation(b0,"(1-x)*(x>0)",error_msg))
            return false;
        if(target_resolution > 0.0f)
        {
            tipl::out() << "regrid pseudo-T1 b0 and mask to " << target_resolution << " mm";
            bool is_mni = false;
            auto mask_vs = target_vs;
            auto mask_R = target_R;
            if(!tipl::command<void,tipl::linear,tipl::io::gz_nifti>(b0,target_vs,target_R,is_mni,"regrid",std::to_string(target_resolution),error_msg) ||
               !tipl::command<void,tipl::majority,tipl::io::gz_nifti>(target_mask,mask_vs,mask_R,is_mni,"regrid",std::to_string(target_resolution),error_msg))
                return false;
        }
        if(debug_t1w)
        {
            tipl::out() << "save pseudo-T1 b0 in dwi space: " << t1w_filename << ".b0.nii.gz";
            tipl::io::gz_nifti(t1w_filename + ".b0.nii.gz",std::ios::out) << target_vs << target_R << b0;
        }
    }

    // brain-extracted T1w
    tipl::image<3> t1w;
    tipl::vector<3> t1w_vs;
    tipl::matrix<4,4> t1w_R;
    {
        tipl::out() << "load T1w: " << t1w_filename;
        if(!(tipl::io::gz_nifti(t1w_filename,std::ios::in) >> t1w >> t1w_vs >> t1w_R >>
             [&](const std::string& e){tipl::error() << (error_msg = e);}))
            return false;
        tipl::out() << "extract T1w brain using unet";
        tipl::ml3d::tissue_seg unet;
        if(!download_unet_model(unet,"human_tissue") || !unet.forward(t1w,t1w_vs))
            return error_msg = unet.error_msg,false;
        auto t1w_mask = unet.data.fg_prob > 0.5f;
        if(t1w_mask.shape() != t1w.shape() || tipl::max_value(t1w_mask) == 0)
            return error_msg = "cannot extract brain from the T1w image",false;
        t1w *= t1w_mask;
        {
            tipl::out() << "correct T1w bias field";
            tipl::image<3> bias_field;
            if(!estimate_bias_field(t1w,bias_field,t1w_vs))
                return error_msg = "cannot correct bias field in the T1w image",false;
            for(auto& each : bias_field)
                each = std::exp(-each);
            t1w *= bias_field;
        }
        tipl::segmentation::normalize_otsu_median(t1w);
        tipl::upper_threshold(t1w,1.0f);
    }

    auto run_reg = [&](auto& r,bool nonlinear)
    {
        return p.run(1,[&](auto&)
        {
            r.linear_reg(tipl::prog_aborted);
            if(nonlinear)
                r.nonlinear_reg(tipl::prog_aborted);
            return true;
        });
    };

    // stage 1: rigid T1w -> target dwi grid
    {
        tipl::out() << "rigid registration of T1w to pseudo-T1 b0";
        tipl::reg::mm_reg<tipl::out> rigid_reg;
        rigid_reg.I[0] = tipl::reg::subject_image_pre(t1w);
        rigid_reg.Is = t1w.shape();
        rigid_reg.Ivs = t1w_vs;
        rigid_reg.IR = t1w_R;
        rigid_reg.It[0] = tipl::reg::template_image_pre(b0);
        rigid_reg.Its = b0.shape();
        rigid_reg.Itvs = target_vs;
        rigid_reg.ItR = target_R;
        rigid_reg.linear_param.reg_type = tipl::reg::rigid_body;
        if(!run_reg(rigid_reg,false))
            return false;
        t1w = rigid_reg.apply_warping<true,tipl::interpolation::cubic>(t1w);
        tipl::lower_threshold(t1w,0.0f);
        if(debug_t1w)
        {
            tipl::out() << "save preprocessed T1w in dwi space: " << t1w_filename << ".dwi.nii.gz";
            tipl::io::gz_nifti(t1w_filename + ".dwi.nii.gz",std::ios::out) << target_vs << target_R << t1w;
        }
    }

    // stage 2: free nonlinear cdm on the target dwi grid
    tipl::out() << "nonlinear registration of pseudo-T1 b0 to T1w";
    tipl::reg::mm_reg<tipl::out> reg;
    reg.I[0] = tipl::reg::subject_image_pre(b0);
    reg.It[0] = tipl::reg::template_image_pre(tipl::filter::gaussian(tipl::image<3>(t1w))); // smoothed like the subject; t1w itself guides the interpolation below
    reg.Is = reg.Its = b0.shape();
    reg.Ivs = reg.Itvs = target_vs;
    reg.IR = reg.ItR = target_R;
    reg.skip_linear = true; // linear_reg still needed to populate J
    reg.param.gradient_type = "y"; // AP-PA: displacement along y only
    if(!run_reg(reg,true))
        return false;
    voxel.R2 = reg.r[0];

    // jacobian of the nonlinear deformation on the target grid
    tipl::out() << "compute jacobian determinant";
    tipl::image<3> jdet;
    tipl::jacobian_determinant_dis(reg.t2f_dis,jdet);
    for(size_t i = 0;i < jdet.size();++i)
        if(target_mask[i] && jdet[i] <= 0.0f)
            return error_msg = "folding found in the nonlinear deformation",false;

    tipl::out() << "warp dwi to " << reg.Its << " at " << reg.Itvs << " mm using t1w-guided interpolation and jacobian modulation";
    reg.to_I_space(native_dim,native_R);
    auto t1w_native = reg.apply_warping<false,tipl::interpolation::linear>(t1w);
    {
        std::vector<tipl::image<3> > this_new_dwi(src_dwi_data.size(),tipl::image<3>(reg.Its));
        tipl::progress prog("warping");
        std::atomic<size_t> p = 0;
        tipl::par_for(reg.Its.depth(),[&](unsigned int z)
        {
            if(prog.aborted())
                return;
            prog(p++,reg.Its.depth());
            for(size_t i = z*reg.Its.plane_size(),end = i+reg.Its.plane_size();i < end;++i)
            {
                tipl::interpolator::linear<3> interp;
                if(!interp.get_location_with_ref(native_dim,t1w_native,t1w[i],reg.to2from[i],3.0f))
                    continue;
                for(size_t v = 0;v < src_dwi_data.size();++v)
                {
                    float value = 0.0f;
                    interp.estimate(src_dwi_data[v],value);
                    this_new_dwi[v][i] = std::max<float>(0.0f,value*jdet[i]);
                }
            }
        });
        if(prog.aborted())
            return false;
        src_dwi_data = std::move(this_new_dwi);
    }
    voxel.dim = reg.Its;
    voxel.vs = reg.Itvs;
    voxel.trans_to_mni = reg.ItR;
    update_dwi_sum();
    tipl::out() << "update mask from the corrected dwi sum";
    update_mask();
    voxel.report += msg;
    return true;
}




std::vector<size_t> src_data::get_sorted_dwi_index(void)
{
    auto sorted_index = tipl::arg_sort(src_bvalues,std::less<float>());
    return std::vector<size_t>(sorted_index.begin(),sorted_index.end());
}
void src_data::flip_b_table(const unsigned char* order)
{
    for(unsigned int index = 0;index < src_bvectors.size();++index)
    {
        float x = src_bvectors[index][order[0]];
        float y = src_bvectors[index][order[1]];
        float z = src_bvectors[index][order[2]];
        src_bvectors[index][0] = x;
        src_bvectors[index][1] = y;
        src_bvectors[index][2] = z;
        if(order[3])
            src_bvectors[index][0] = -src_bvectors[index][0];
        if(order[4])
            src_bvectors[index][1] = -src_bvectors[index][1];
        if(order[5])
            src_bvectors[index][2] = -src_bvectors[index][2];
    }
}



extern std::vector<std::filesystem::path> fib_template_list;
bool src_data::check_b_table(bool use_template)
{
    if(voxel.report.find("rotated") != std::string::npos)
    {
        error_msg = "cannot check b-table after aligning ac-pc or rotating image volume. Please make sure the b-table directions are correct before rotating image volume.";
        return false;
    }

    tipl::progress prog("checking b_table");

    // reconstruct DTI using original data and b-table
    {
        auto other_output = voxel.other_output;
        voxel.other_output = std::string();

        if(!reconstruct2<ReadDWIData,
                Dwi2Tensor>("checking b-table"))
            throw std::runtime_error("aborted");

        voxel.other_output = other_output;


    }

    const unsigned char order[24][6] = {
                            {0,1,2,0,0,0},{0,1,2,1,0,0},{0,1,2,0,1,0},{0,1,2,0,0,1},
                            {0,2,1,0,0,0},{0,2,1,1,0,0},{0,2,1,0,1,0},{0,2,1,0,0,1},
                            {1,0,2,0,0,0},{1,0,2,1,0,0},{1,0,2,0,1,0},{1,0,2,0,0,1},
                            {1,2,0,0,0,0},{1,2,0,1,0,0},{1,2,0,0,1,0},{1,2,0,0,0,1},
                            {2,1,0,0,0,0},{2,1,0,1,0,0},{2,1,0,0,1,0},{2,1,0,0,0,1},
                            {2,0,1,0,0,0},{2,0,1,1,0,0},{2,0,1,0,1,0},{2,0,1,0,0,1}};
    const char txt[24][7] = {".012",".012fx",".012fy",".012fz",
                             ".021",".021fx",".021fy",".021fz",
                             ".102",".102fx",".102fy",".102fz",
                             ".120",".120fx",".120fy",".120fz",
                             ".210",".210fx",".210fy",".210fz",
                             ".201",".201fx",".201fy",".201fz"};

    tipl::reg::mm_reg<tipl::out> reg;
    std::shared_ptr<fib_data> template_fib(new fib_data);
    if(use_template && template_fib->load_template_fib(voxel.template_id,voxel.vs[2]))
    {
        tipl::progress prog("registering to template");
        reg.modality_names = {"iso"};
        reg.It[0] = tipl::reg::template_image_pre(tipl::image<3>(template_fib->get_iso()));
        reg.Itvs = template_fib->vs;
        reg.ItR = template_fib->trans_to_mni;
        reg.Its = template_fib->dim;
        reg.It_is_mni = true;
        // dwi is already the output of subject_image_pre() (see update_dwi_sum()); running it through
        // subject_image_pre() again here used to double-blur/re-normalize it, degenerating the moment-based
        // initial guess in estimate_affine_param() to all zeros and leaving the search to drift unbounded
        reg.I[0] = tipl::image<3,unsigned char>(dwi);
        reg.Ivs = voxel.vs;
        reg.IR = voxel.trans_to_mni;
        reg.Is = dwi.shape();
        reg.match_resolution(true);
        if(!prog.run(1,[&](auto&)
        {
            reg.linear_reg(tipl::prog_aborted);
            reg.nonlinear_reg(tipl::prog_aborted);
            return true;
        }))
        {
            template_fib.reset();
            return false;
        }
        if(reg.r[0] < 0.3f)
            tipl::warning() << "poor registration found. check b-table may not be reliable using template";
    }
    else
        template_fib.reset();


    if(template_fib.get())
    {
        voxel.recon_report <<
        " The accuracy of b-table orientation was examined by comparing fiber orientations with those of a population-averaged template (Yeh et al., Neuroimage 178, 57-68, 2018).";
    }
    else
    {
        voxel.recon_report <<
        " The b-table was checked by an automatic quality control routine to ensure its accuracy (Schilling et al. MRI, 2019).";
    }



    auto flip_fib_dir = [](auto& dir,const auto* order)
    {
        for(size_t j = 0;j < dir.size();++j)
        {
            dir[j] = tipl::vector<3>(dir[j][order[0]],dir[j][order[1]],dir[j][order[2]]);
            if(order[3])
                dir[j][0] = -dir[j][0];
            if(order[4])
                dir[j][1] = -dir[j][1];
            if(order[5])
                dir[j][2] = -dir[j][2];
        }
    };

    float result[24] = {0};
    const float* fib_fa = voxel.fib_fa.data();
    float otsu = tipl::segmentation::otsu_threshold(voxel.fib_fa);
    for(int i = 0;i < 24;++i)// 0 is the current score
    {
        std::vector<tipl::vector<3> > new_dir(voxel.fib_dir);
        if(i)
            flip_fib_dir(new_dir,order[i]);

        if(template_fib.get()) // comparing with hcp 2mm template
        {
            double sum_cos = 0.0,ncount = 0.0;
            auto template_dim = template_fib->dim;
            size_t sz = template_dim.size();
            for(tipl::pixel_index<3> index(template_dim);index < sz;++index)
            {
                float fa = template_fib->dir.fa[0][index.index()];
                if(fa < template_fib->dir.fa_otsu)
                    continue;
                tipl::vector<3> offset(index);
                offset += tipl::vector<3>(template_fib->dir.get_fib(index.index(),0))*0.1f;
                // sample the nonlinear warp field directly: pos is the template voxel mapped into subject
                // space, dir is a nearby point along the fiber mapped the same way, so their difference
                // gives the locally warped fiber direction (replaces the old bare affine T(pos)/T(dir))
                tipl::vector<3> pos(reg.to2from[index.index()]),dir(tipl::estimate(reg.to2from,offset));
                dir -= pos;
                dir.normalize();
                pos.round();
                if(voxel.dim.is_valid(pos))
                {
                    size_t sub_index = tipl::pixel_index<3>(pos.begin(),voxel.dim).index();
                    float w = fa*fib_fa[sub_index];
                    sum_cos += w*std::abs(double(new_dir[sub_index]*dir));
                    ncount += w;
                }
            }
            result[i] = ncount > 0.0 ? float(sum_cos/ncount) : 0.0f; // ncount==0 means no template/subject overlap; report 0 rather than NaN
        }
        else
            // for animal studies, use fiber coherence index
            result[i] = evaluate_fib(voxel.dim,otsu,fib_fa,[&](uint32_t pos){return new_dir[pos];});
    }
    long best = long(std::max_element(result,result+24)-result);
    tipl::out sp;
    for(int i = 0;i < 24;++i)
    {
        if(i == best)
            sp << (txt[i]+1) << "=BEST";
        else
            sp << (txt[i]+1) << "=-" << std::fixed << std::setprecision(1) << (100.0f * (result[best] - result[i]) / (result[best] + 1.0f)) << "%";
        if(i % 8 == 7)
            sp << std::endl;
        else
            sp << ",";
    }

    if(result[best] > result[0])
    {
        sp << "b-table corrected by " << txt[best] << " for " << file_name << std::endl;
        flip_b_table(order[best]);
        voxel.load_from_src(*this);
        error_msg = "The b-table was corrected by flipping ";
        error_msg += txt[best];
        voxel.recon_report << " " << error_msg << ".";
    }
    else
        error_msg = "The b-table orientation is correct.";
    return true;
}

bool src_data::load_intro(const std::filesystem::path& file_name)
{
    std::ifstream file(file_name);
    if(!file)
        return error_msg = "cannot open " + file_name.u8string(),false;
    voxel.intro = std::string((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    tipl::out() << "read intro: " << std::string(voxel.intro.begin(),
                                                 voxel.intro.begin()+std::min<size_t>(voxel.intro.size(),64)) << "...";
    return true;
}
double sum_dif(const float* I1,const float* I2,size_t size)
{
    double dif = 0.0;
    for(size_t i = 0;i < size;++i)
        dif += std::fabs(double(I1[i])-double(I2[i]));
    return dif;
}

std::vector<std::pair<size_t,size_t> > src_data::get_bad_slices(void)
{
    std::vector<std::pair<size_t,size_t> > result;
    std::mutex result_mutex;

    const size_t data_sz = src_dwi_data.size();
    const size_t plane_size = voxel.dim.plane_size();
    const size_t depth = voxel.dim.depth();

    tipl::par_for(data_sz, [&](size_t index)
    {
        for(size_t z = 1, pos = plane_size; z + 1 < depth; ++z, pos += plane_size)
        {
            auto I = src_dwi_data[index].data()+pos;
            auto dif_lower = sum_dif(I-plane_size,I,plane_size);
            auto dif_upper = sum_dif(I+plane_size,I,plane_size);
            auto dif_upper_lower = sum_dif(I+plane_size,I-plane_size,plane_size);

            if(dif_lower + dif_upper > dif_upper_lower * 2)
            {
                std::lock_guard<std::mutex> lock(result_mutex);
                result.push_back(std::make_pair(index, z));
            }
        }
    });

    return result;
}

float masked_correlation(const float* I1_ptr,const float* I2_ptr,tipl::image<3,unsigned char>& mask)
{
    std::vector<float> I1,I2;
    I1.reserve(mask.size());
    I2.reserve(mask.size());
    for(size_t i = 0,sz = mask.size();i < sz;++i)
        if(mask[i])
        {
            I1.push_back(I1_ptr[i]);
            I2.push_back(I2_ptr[i]);
        }
    return float(tipl::correlation(I1.begin(),I1.end(),I2.begin()));
}
std::pair<float,float> src_data::quality_control_neighboring_dwi_corr(void)
{
    std::vector<std::pair<size_t,size_t> > corr_pairs;
    for(size_t i = 0;i < src_bvalues.size();++i)
    {
        if(src_bvalues[i] == 0.0f)
            continue;
        float min_dis = std::numeric_limits<float>::max();
        size_t min_j = 0;
        for(size_t j = 0;j < src_bvalues.size();++j)
        {
            if(i == j || src_bvalues[j] == 0.0f)
                continue;
            tipl::vector<3> v1(src_bvectors[i]),v2(src_bvectors[j]);
            v1 *= std::sqrt(src_bvalues[i]);
            v2 *= std::sqrt(src_bvalues[j]);
            if(v1 == v2)
                continue;
            float dis = std::min<float>(float((v1-v2).length()),
                                        float((v1+v2).length()));
            if(dis < min_dis)
            {
                min_dis = dis;
                min_j = j;
            }
        }
        if(i > min_j)
            corr_pairs.push_back(std::make_pair(i,min_j));
    }
    std::vector<float> masked_ndc(corr_pairs.size()),ndc(corr_pairs.size());
    for(size_t index = 0;index < corr_pairs.size();++index)
    {
        size_t i1 = corr_pairs[index].first;
        size_t i2 = corr_pairs[index].second;
        ndc[index] = float(tipl::correlation(src_dwi_data[i1].begin(),src_dwi_data[i1].end(),src_dwi_data[i2].begin()));
        masked_ndc[index] = masked_correlation(src_dwi_data[i1].data(),src_dwi_data[i2].data(),voxel.mask);
    }
    return std::make_pair(tipl::mean(ndc),tipl::mean(masked_ndc));
}

float src_data::dwi_contrast(void)
{
    std::vector<size_t> dwi_self,dwi_neighbor,dwi_ortho;
    for(size_t i = 0;i < src_bvalues.size();++i)
    {
        if(src_bvalues[i] == 0.0f)
            continue;
        float min_dis1 = std::numeric_limits<float>::max();
        size_t min_j1 = 0;
        float min_dis2 = std::numeric_limits<float>::max();
        size_t min_j2 = 0;

        tipl::vector<3> v1(src_bvectors[i]);
        v1 *= std::sqrt(src_bvalues[i]);
        auto v1_length2 = v1.length2();
        auto v1_length = std::sqrt(v1_length2);

        for(size_t j = 0;j < src_bvalues.size();++j)
        {
            if(i == j || src_bvalues[j] == 0.0f)
                continue;
            tipl::vector<3> v2(src_bvectors[j]);
            v2 *= std::sqrt(src_bvalues[j]);
            // looking for the neighboring DWI
            if(v1 == v2)
                continue;
            float dis1 = std::min<float>(float((v1-v2).length()),
                                        float((v1+v2).length()));
            if(dis1 < min_dis1)
            {
                min_dis1 = dis1;
                min_j1 = j;
            }

            // looking for the contrast DWI
            auto p1 = v1;
            p1 *= v1*v2;
            p1 /= v1_length2;
            auto p2 = v2;
            p2 -= p1;
            p2 *= v1_length/p2.length();
            float dis2 = (v2-p2).length();
            if(dis2 < min_dis2)
            {
                min_dis2 = dis2;
                min_j2 = j;
            }
        }
        dwi_self.push_back(i);
        dwi_neighbor.push_back(min_j1);
        dwi_ortho.push_back(min_j2);
    }
    std::vector<float> ndc(dwi_self.size()),odc(dwi_self.size());
    tipl::par_for(dwi_self.size(),[&](size_t index)
    {
        ndc[index] = masked_correlation(src_dwi_data[dwi_self[index]].data(),src_dwi_data[dwi_neighbor[index]].data(),voxel.mask);
        odc[index] = masked_correlation(src_dwi_data[dwi_self[index]].data(),src_dwi_data[dwi_ortho[index]].data(),voxel.mask);
    });
    return tipl::mean(ndc)/tipl::mean(odc);

}


int64_t src_data::bottom_top_difference(void)
{
    size_t size = dwi.plane_size()*std::min(3,dwi.height()/2);
    return std::accumulate(dwi.begin(),dwi.begin()+size,int64_t(0)) - std::accumulate(dwi.end()-size,dwi.end(),int64_t(0));
}
int64_t src_data::anterior_posterior_difference(void)
{
    tipl::vector<3,int> range_min,range_max;
    tipl::bounding_box(voxel.mask,range_min,range_max);
    auto I = voxel.mask;
    tipl::crop(I,range_min,range_max);
    size_t anterior_sum = 0;
    size_t posterior_sum = 0;
    size_t sz = I.size();
    for(tipl::pixel_index<3> pos(I.shape());pos < sz;++pos)
    {
        if(!I[pos.index()])
            continue;
        if(pos.y() < (I.height() >> 1))
            ++anterior_sum;
        if(pos.y() > (I.height() >> 1))
            ++posterior_sum;
    }
    return posterior_sum - anterior_sum;
}
void src_data::correction_axis(void)
{
    int long_axis_dir = long_axis_direction();
    tipl::out() << "long axis direction: " << long_axis_dir;
    size_t op_count = 0;
    if(long_axis_dir == 0)
    {
        command({"swap_xy"});
        ++op_count;
    }
    else
        if(long_axis_dir == 2)
        {
            command({"swap_yz"});
            ++op_count;
        }

    int sym_axis_dir = symmetric_axis_direction();
    tipl::out() << "symmetric axis direction: " << int(sym_axis_dir);
    if(sym_axis_dir == 1)
    {
        command({"swap_xy"});
        ++op_count;
    }
    else
        if(sym_axis_dir == 2)
        {
            command({"swap_xz"});
            ++op_count;
        }

    if(!op_count)
        return;

    int64_t bottom_top_dif = bottom_top_difference();
    tipl::out() << "bottom and top slices difference: " << bottom_top_dif;
    if(bottom_top_dif < 0)
    {
        command({"flip_z"});
        ++op_count;
    }
    int64_t anterior_posterior_dif = anterior_posterior_difference();
    tipl::out() << "anterior and posterior mask difference: " << anterior_posterior_dif;
    if(anterior_posterior_dif < 0)
    {
        command({"flip_y"});
        ++op_count;
    }

    if(op_count & 1)
        command({"flip_x"});
}
std::vector<std::pair<std::string,std::string> > legacy_cmd{
    {"[Step T2a][Open]","mask_open"},
    {"[Step T2a][Erosion]","mask_erosion"},
    {"[Step T2a][Dilation]","mask_dilation"},
    {"[Step T2a][Unet]","mask_from_unet"},
    {"[Step T2a][Defragment]","mask_defragment"},
    {"[Step T2a][Slice Defragment]","mask_slice_defragment"},
    {"[Step T2a][Smoothing]","mask_smoothing"},
    {"[Step T2a][Fit]","mask_fit"},
    {"[Step T2a][Negate]","mask_negate"},
    {"[Step T2a][Template]","mask_from_template"},
    {"[Step T2a][Threshold]","mask_threshold"},
    {"[Step T2a][Remove Background]","mask_remove_background"},
    {"[Step T2][File][Save Src File]","save_src"},
    {"[Step T2][File][Save 4D NIFTI]","save_nifti"},
    {"[Step T2][File][Save B0]","save_b0"},
    {"[Step T2][File][Save DWI Sum]","save_dwi_sum"},
    {"[Step T2][Edit][Image swap xy]","swap_xy"},
    {"[Step T2][Edit][Image swap yz]","swap_yz"},
    {"[Step T2][Edit][Image swap xz]","swap_xz"},
    {"[Step T2][Edit][Image flip x]","flip_x"},
    {"[Step T2][Edit][Image flip y]","flip_y"},
    {"[Step T2][Edit][Image flip z]","flip_z"},
    {"[Step T2][Edit][Resample]","resample"},
    {"[Step T2][Edit][Align ACPC]","align_acpc"},
    {"[Step T2][Edit][Crop Background]","crop_background"},
    {"[Step T2][Edit][Masking Background Signals]","mask_background_signals"},
    {"[Step T2][Edit][Overwrite Voxel Size]","set_voxel_size"},
    {"[Step T2][Edit][Smooth Signals]","smooth_signals"},
    {"[Step T2][B-table][Check B-table]","check_btable"},
    {"[Step T2][B-table][Check B-table2]","check_btable2"},
    {"[Step T2][B-table][flip bx]","flip_bx"},
    {"[Step T2][B-table][flip by]","flip_by"},
    {"[Step T2][B-table][flip bz]","flip_bz"},
    {"[Step T2][B-table][swap bxby]","swap_bxby"},
    {"[Step T2][B-table][swap bybz]","swap_bybz"},
    {"[Step T2][B-table][swap bxbz]","swap_bxbz"},
    {"[Step T2][Corrections][TOPUP]","topup"},
    {"[Step T2][Corrections][TOPUP EDDY]","topup_eddy"},
    {"[Step T2][Corrections][EDDY]","eddy"},
    {"[Step T2][Corrections][Motion Correction]","motion_correction"},
    {"[Step T2][Corrections][Bias Field]","bias_field_correction"},
    {"[Step T2][Corrections][By T1w]","correct_by_t1w"},
    {"[Step T2][Corrections][By T2w]","correct_by_t2w"},
    {"[Step T2][Corrections][Volume Orientation Correction]","orientation_correction"},
    {"[Step T2][Reconstruction]","reconstruction"},
    {"[Step T2b(2)][Partial FOV]","partial_fov"}};
std::string to_cmd(const std::string& cmd)
{
    for(const auto& [old_cmd,new_cmd] : legacy_cmd)
        if(cmd == old_cmd)
            return tipl::warning() << "legacy command " << old_cmd << " will soon be replaced by " << new_cmd,new_cmd;
    return cmd;
}
bool src_data::run_steps(const std::string& reg_file_name,const std::string& ref_steps)
{
    std::istringstream in(ref_steps);
    std::string step;
    std::vector<std::string> cmds,params;
    while(std::getline(in,step))
    {
        if(step.empty() || (!tipl::begins_with(step,"scheme_balance") && tipl::contains("\n"+voxel.steps,"\n"+step+"\n"))) // a step this file already has is passed
                                                                                                         // (scheme_balance checks the scheme itself)
            continue;
        size_t pos = step.find('=');
        std::string cmd,param;
        if(pos == std::string::npos) // a legacy bracketed step or a plain command such as scheme_balance
        {
            auto end = step.find_last_of(']');
            cmd = end == std::string::npos ? step : step.substr(0,end+1);
        }
        else
        {
            cmd = step.substr(0,pos);
            param = step.substr(pos+1,step.size()-pos-1);
        }
        cmd = to_cmd(cmd);
        auto file = param.substr(0,param.find('|')); // a file parameter, before the |<mm> of correct_by_t1w
        bool output = tipl::begins_with(cmd,"save_"); // an output name (also .txt, .bval, .bvec), matched but not yet existing
        if(output || tipl::ends_with(file,{".sz",".gz",".rz"}))
        {
            if(!tipl::match_files(reg_file_name,file,file_name.u8string(),file) || (!output && !std::filesystem::exists(file)))
                return error_msg = step + " cannot find a matched file for " + file_name.u8string(),false;
            param.replace(0,param.find('|'),file);
        }
        cmds.push_back(cmd);
        params.push_back(param);
    }
    if(src_dwi_data.empty()) // a file name without loaded data: only its matched files (e.g. its T1w) are checked
        return true;
    if(!cmds.empty())
    {
        tipl::progress prog("apply operations");
        for(size_t index = 0;prog(index,cmds.size());++index)
            if(!command({cmds[index],params[index]}))
                return error_msg +=  "at " + cmds[index],false;
    }
    return true;
}
extern std::vector<std::filesystem::path> qa_template_list;
static std::vector<tissue_model> fit_shells(src_data& src);
bool src_data::command(std::vector<std::string> cmds)
{
    cmds.resize(2);
    std::string cmd = cmds[0],param = cmds[1];
    auto log_step = [&](void)
    {
        voxel.steps += param.empty() ? (cmd+"\n") : (cmd+"="+param+"\n");
        return true;
    };

    if(cmd == "set_param" || cmd == "set_params" || cmd == "list_param")
    {
        auto make_entry = [](const char* name,auto& field)
        {
            using T = std::decay_t<decltype(field)>;
            return std::make_tuple(std::string(name),
                std::function<std::string(void)>([&field]()
                {
                    if constexpr(std::is_same_v<T,std::string>)
                        return field;
                    else
                        return std::to_string(field);
                }),
                std::function<void(const std::string&)>([&field](const std::string& v)
                {
                    if constexpr(std::is_same_v<T,std::string>)
                        field = v;
                    else if constexpr(std::is_floating_point_v<T>)
                        field = T(std::stof(v));
                    else
                        field = T(std::stoll(v));
                }));
        };
        std::vector<std::tuple<std::string,std::function<std::string(void)>,std::function<void(const std::string&)> > > params{
            make_entry("method",voxel.method_id),
            make_entry("thread_count",voxel.thread_count),
            make_entry("other_output",voxel.other_output),
            make_entry("dti_ignore_high_b",voxel.dti_ignore_high_b),
            make_entry("r2_weighted",voxel.r2_weighted),
            make_entry("param",voxel.param[0]),
            make_entry("template",voxel.template_id),
            make_entry("qsdr_reso",voxel.qsdr_reso),
            make_entry("reg_resolution",voxel.reg_param.resolution),
            make_entry("reg_speed",voxel.reg_param.speed),
            make_entry("reg_smoothing",voxel.reg_param.smoothing),
            make_entry("hist_downsampling",voxel.hist_downsampling),
            make_entry("hist_raw_smoothing",voxel.hist_raw_smoothing),
            make_entry("hist_tensor_smoothing",voxel.hist_tensor_smoothing)};
        params.push_back(std::make_tuple(std::string("hist_resolution"),
            std::function<std::string(void)>([&](){return std::to_string(voxel.vs[0]);}),
            std::function<void(const std::string&)>([&](const std::string& v)
            {voxel.vs[0] = voxel.vs[1] = voxel.vs[2] = std::stof(v);})));

        if(cmd == "list_param")
        {
            auto print = [&](const std::string& name,const std::string& value)
            {tipl::out() << name << "\t" << value;};
            if(param.empty() || param == "all")
            {
                for(const auto& [name,get,set] : params)
                    print(name,get());
                return true;
            }
            for(const auto& [name,get,set] : params)
                if(name == param)
                {
                    print(name,get());
                    return true;
                }
            return error_msg = "invalid parameter: "+param,false;
        }
        // set_param and set_params both accept name=value[&name=value...]
        if(param.empty())
            return error_msg = "missing name=value assignment",false;
        std::vector<std::pair<std::function<void(const std::string&)>,std::string> > assignments;
        for(const auto& each : tipl::split(param,'&'))
        {
            auto pos = each.find('=');
            if(pos == std::string::npos)
                return error_msg = "invalid assignment: "+each,false;
            auto name = each.substr(0,pos);
            auto value = each.substr(pos+1);
            if(name == "template" && size_t(std::stoll(value)) >= qa_template_list.size())
                return error_msg = "invalid template index: "+value,false;
            if(name == "thread_count" && (std::stoi(value) < 1 || std::stoi(value) > tipl::max_thread_count))
                return error_msg = "thread_count must be between 1 and "+std::to_string(tipl::max_thread_count),false;
            bool found = false;
            for(const auto& [pname,get,set] : params)
                if(pname == name)
                {
                    assignments.push_back({set,value});
                    found = true;
                    break;
                }
            if(!found)
                return error_msg = "invalid parameter: "+name,false;
        }
        for(const auto& [set,value] : assignments)
            set(value);
        return log_step();
    }

    tipl::progress prog(cmd,true);
    if(!param.empty())
        tipl::out() << "param: " << param;
    if(tipl::begins_with(cmd,"save_"))
    {
        if(param.empty())
            return error_msg = "please assign file name",false;
        return cmd == "save_src" || cmd == "save_nifti" ? save_to_file(param) :
               cmd == "save_b0" ? save_b0_to_nii(param) :
               cmd == "save_dwi_sum" ? save_dwi_sum_to_nii(param) :
               cmd == "save_b_table" ? save_b_table(param) :
               cmd == "save_bval" ? save_bval(param) :
               cmd == "save_bvec" ? save_bvec(param) : (error_msg = "unknown command: " + cmd,false);
    }
    if(cmd == "scheme_balance") // e.g. =o3,o4; an already balanced scheme passes (checked by the dwi count of each shell)
        return scheme_balance(param) && log_step();
    if(cmd == "correct_signal_drift") // already applied: passed
        return tipl::contains(voxel.steps,cmd) || (correct_signal_drift() && log_step());
    if(cmd == "remove") // DWI index ranges and b-value conditions, e.g. 1,3:5,8:end or b>3000 or b<100
    {
        const size_t n = src_bvalues.size();
        std::vector<unsigned char> removed(n);
        auto parse = [](const std::string& text,size_t& value)
        {
            auto [p,e] = std::from_chars(text.data(),text.data()+text.size(),value);
            return e == std::errc{} && p == text.data()+text.size();
        };
        for(const auto& text : tipl::split(param,','))
        {
            if(text.size() > 1 && text[0] == 'b' && (text[1] == '>' || text[1] == '<'))
            {
                char* end;
                float b = std::strtof(text.c_str()+2,&end);
                if(end == text.c_str()+2 || *end)
                    return error_msg = "invalid remove: " + text,false;
                for(size_t i = 0;i < n;++i)
                    if(text[1] == '>' ? src_bvalues[i] > b : src_bvalues[i] < b)
                        removed[i] = 1;
                continue;
            }
            auto range = tipl::split(text,':');
            size_t from,to;
            if(range.empty() || range.size() > 2 || !parse(range[0],from) || from >= n)
                return error_msg = "invalid remove: " + text,false;
            to = range.size() == 1 ? from : n-1;
            if(range.size() == 2 && range[1] != "end" && (!parse(range[1],to) || to >= n || from > to))
                return error_msg = "invalid remove: " + text,false;
            std::fill(removed.begin()+from,removed.begin()+to+1,1);
        }
        size_t out = 0;
        for(size_t i = 0;i < n;++i)
            if(!removed[i])
            {
                src_dwi_data[out].swap(src_dwi_data[i]);
                src_bvalues[out] = src_bvalues[i];
                src_bvectors[out++] = src_bvectors[i];
            }
        if(out == n)
            return error_msg = "no DWI matched remove",false;
        if(!out)
            return error_msg = "remove cannot remove all DWI",false;
        src_dwi_data.resize(out);
        src_bvalues.resize(out);
        src_bvectors.resize(out);
        update_dwi_sum();
        if(!tipl::contains(voxel.report," Reconstruction was conducted on a subset of DWI."))
            voxel.report += " Reconstruction was conducted on a subset of DWI.";
        tipl::out() << "current DWI count: " << out;
        return log_step();
    }
    if(cmd == "add_other_image") // param: [name:]file, the name defaulting to the file name
    {
        auto pos = param.find(':');
        bool named = pos != std::string::npos && pos != 1 && !tipl::begins_with(param,{"http","fdh://"});
        std::filesystem::path path = named ? param.substr(pos+1) : param;
        if(!add_other_image(named ? param.substr(0,pos) : tipl::remove_all_suffix(path.filename().u8string()),path))
            return false;
        return log_step();
    }

    if(cmd == "mask_open")
    {
        if(!std::filesystem::exists(param))
        {
            error_msg = param;
            error_msg += " does not exist";
            return false;
        }
        ROIRegion region(voxel.dim,voxel.vs);
        if(!region.load_region_from_file(param))
            return error_msg = "cannot load mask: " + param,false;
        auto mask = region.to_mask();
        if(mask.shape() != voxel.dim)
            return error_msg = "mask dimension does not match source data",false;
        mask.swap(voxel.mask);
        return log_step();
    }
    if(cmd == "mask_erosion")
    {
        if(voxel.mask.depth() == 1)
        {
            auto slice = voxel.mask.slice_at(0);
            tipl::morphology::erosion(slice);
        }
        else
            tipl::morphology::erosion(voxel.mask);
        return log_step();
    }
    if(cmd == "mask_dilation")
    {
        if(voxel.mask.depth() == 1)
        {
            auto slice = voxel.mask.slice_at(0);
            tipl::morphology::dilation(slice);
        }
        else
            tipl::morphology::dilation(voxel.mask);
        return log_step();
    }
    if(cmd == "mask_from_unet")
    {
        if(!mask_from_unet())
            return false;
        return log_step();
    }
    if(cmd == "mask_default")
    {
        update_mask();
        return log_step();
    }
    if(cmd == "mask_defragment")
    {
        if(voxel.mask.depth() == 1)
            tipl::morphology::defragment(voxel.mask.slice_at(0));
        else
            tipl::morphology::defragment(voxel.mask);
        return log_step();
    }
    if(cmd == "mask_slice_defragment")
    {
        tipl::morphology::fill_holes_by_slice(voxel.mask);
        return log_step();
    }
    if(cmd == "mask_smoothing")
    {
        if(voxel.mask.depth() == 1)
            tipl::morphology::smoothing(voxel.mask.slice_at(0));
        else
            tipl::morphology::smoothing(voxel.mask);
        return log_step();
    }
    if(cmd == "mask_fit")
    {
        tipl::morphology::fit(voxel.mask,dwi);
        return log_step();
    }
    if(cmd == "mask_negate")
    {
        tipl::morphology::negate(voxel.mask);
        return log_step();
    }
    if(cmd == "mask_from_template")
    {
        if(!mask_from_template())
            return false;
        return log_step();
    }
    if(cmd == "mask_threshold")
    {
        int threshold;
        if(param.empty())
        {
            bool ok = true;
            threshold = (voxel.dim[2] < 200) ?
                    QInputDialog::getInt(nullptr,QApplication::applicationName(),"Please assign the threshold",
                                                         int(tipl::segmentation::otsu_threshold(dwi)),
                                                         0,255,10,&ok)
                    :QInputDialog::getInt(nullptr,QApplication::applicationName(),"Please assign the threshold");
            if (!ok)
                return true;
        }
        else
            threshold = std::stoi(param);
        voxel.mask = dwi > threshold;
        param = std::to_string(threshold);
        return log_step();
    }
    if(cmd == "mask_background_signals" || cmd == "probabilistic_masking")
    {
        if(param.empty())
            return error_msg = "please assign file name",false;
        tipl::image<3> prob;
        if(!(tipl::io::gz_nifti(param,std::ios::in) >> prob >>
             [&](const std::string& e){tipl::error() << (error_msg = e);}))
            return false;
        if(prob.shape() != dwi.shape())
            return error_msg = "mask has a different image dimension",false;
        tipl::par_for(src_dwi_data.size(),[&](size_t index)
        {
            src_dwi_data[index] *= prob;
        });
        voxel.mask = prob > 0.0f;
        update_dwi_sum();
        return log_step();
    }
    if(cmd == "mask_remove_background")
    {
        tipl::preserve(dwi,voxel.mask);
        for(size_t index = 0;index < src_dwi_data.size();++index)
            tipl::preserve(src_dwi_data[index],voxel.mask);
        apply_mask = true;
        return log_step();
    }
    if(cmd == "set_voxel_size")
    {
        tipl::vector<3> vs;
        std::istringstream in(param);
        if(!(in >> vs[0] >> vs[1] >> vs[2]) || vs[0] <= 0.0f || vs[1] <= 0.0f || vs[2] <= 0.0f)
            return error_msg = "set_voxel_size expects three positive numbers",false;
        voxel.vs = vs;
        voxel.report = get_report();
        return log_step();
    }
    if(cmd == "smooth_signals")
    {
        smoothing();
        return log_step();
    }
    if(cmd == "crop_background")
    {
        int border = param.empty() ? 0 : std::stoi(param);
        if(border < 0)
            return error_msg = "crop_background must be non-negative",false;
        trim(size_t(border));
        return log_step();
    }
    if(cmd == "flip_x")
    {
        flip_dwi(0);
        return log_step();
    }
    if(cmd == "flip_y")
    {
        flip_dwi(1);
        return log_step();
    }
    if(cmd == "flip_z")
    {
        flip_dwi(2);
        return log_step();
    }
    if(cmd == "swap_xy")
    {
        flip_dwi(3);
        return log_step();
    }
    if(cmd == "swap_yz")
    {
        flip_dwi(4);
        return log_step();
    }
    if(cmd == "swap_xz")
    {
        flip_dwi(5);
        return log_step();
    }
    if(cmd == "resample")
    {
        float reso = std::stof(param);
        if(reso <= 0.0f)
            return error_msg = "resample resolution must be positive",false;
        resample(tipl::vector<3>(reso,reso,reso));
        return log_step();
    }
    if(cmd == "align_acpc")
    {
        float reso = param.empty() ? voxel.vs[0] : std::stof(param);
        if(reso <= 0.0f)
            return error_msg = "align_acpc resolution must be positive",false;
        if(!align_acpc(reso))
            return false;
        return log_step();
    }
    if(cmd == "convert_to_template") // param: the template SRC, its space and b-table taken in one spatial interpolation
    {
        src_data space;
        if(!space.load_from_file(param))
            return error_msg = space.error_msg,false;
        auto models = fit_shells(space);
        if(models.empty())
            return error_msg = space.error_msg,false;
        return align_acpc(space.voxel.vs[0],&space,&models) && log_step();
    }
    // correct for b-table orientation
    if(cmd == "check_btable")
    {
        if(!check_b_table(true))
            return false;
        return log_step();
    }
    if(cmd == "regenerate_btable" || cmd == "convert_btable" || cmd == "load_bval" || cmd == "load_bvec") // param: the reference or target SRC, or the bval/bvec file
    {
        if(!(cmd == "regenerate_btable" ? regenerate_b_table(param) : cmd == "convert_btable" ? convert_b_table(param) : load_bval_or_bvec(param,cmd == "load_bvec")))
            return false;
        return log_step();
    }
    if(cmd == "check_btable2")
    {
        if(!check_b_table(false))
            return false;
        return log_step();
    }
    if(cmd == "flip_bx")
    {
        for(size_t i = 0;i < src_bvectors.size();++i)
            src_bvectors[i][0] = -src_bvectors[i][0];
        return log_step();
    }
    if(cmd == "flip_by")
    {
        for(size_t i = 0;i < src_bvectors.size();++i)
            src_bvectors[i][1] = -src_bvectors[i][1];
        return log_step();
    }
    if(cmd == "flip_bz")
    {
        for(size_t i = 0;i < src_bvectors.size();++i)
            src_bvectors[i][2] = -src_bvectors[i][2];
        return log_step();
    }
    if(cmd == "swap_bxby")
    {
        for(size_t i = 0;i < src_bvectors.size();++i)
            std::swap(src_bvectors[i][0],src_bvectors[i][1]);
        return log_step();
    }
    if(cmd == "swap_bybz")
    {
        for(size_t i = 0;i < src_bvectors.size();++i)
            std::swap(src_bvectors[i][1],src_bvectors[i][2]);
        return log_step();
    }
    if(cmd == "swap_bxbz")
    {
        for(size_t i = 0;i < src_bvectors.size();++i)
            std::swap(src_bvectors[i][0],src_bvectors[i][2]);
        return log_step();
    }
    if(cmd == "topup")
    {
        if(!load_existing_corrections())
        {
            if(!get_rev_pe(param) || !run_topup() || !run_applytopup())
                return false;
        }
        return log_step();
    }
    if(cmd == "topup_eddy")
    {
        if(!load_existing_corrections())
        {
            if(get_rev_pe(param))
            {
                if(!run_topup())
                    return false;
            }
            else
            {
                tipl::warning() << error_msg;
                tipl::warning() << "skip topup";
            }
            if(!run_eddy())
                return false;
        }
        return log_step();
    }
    if(cmd == "eddy")
    {
        if(!load_existing_corrections())
        {
            if(!run_eddy())
                return false;
        }
        return log_step();
    }
    if(cmd == "motion_correction")
    {
        if(!correct_motion())
            return false;
        return log_step();
    }
    if(cmd == "bias_field_correction")
    {
        if(!correct_bias_field())
            return false;
        return log_step();
    }

    if(cmd == "correct_by_t1w" || cmd == "correct_by_t2w")
    {
        auto pos = param.find_last_of('|');
        if(!correct_distortion_by_t1w(param.substr(0,pos),pos == std::string::npos ? 0.0f : std::stof(param.substr(pos+1))))
            return false;
        return log_step();
    }
    if(cmd == "orientation_correction")
    {
        correction_axis();
        return log_step();
    }
    if(cmd == "partial_fov")
    {
        tipl::vector<3> pmin,pmax;
        std::istringstream in(param);
        if(!(in >> pmin >> pmax))
            return error_msg = "partial_fov expects \"xmin ymin zmin xmax ymax zmax\"",false;
        voxel.partial_min = pmin;
        voxel.partial_max = pmax;
        return log_step();
    }
    error_msg = "unknown command: ";
    error_msg += cmd;
    return false;
}

// 0: x  1: y  2: z
// 3: xy 4: yz 5: xz
void src_data::flip_dwi(unsigned char type)
{
    for(unsigned int index = 0;index < src_bvectors.size();++index)
    {
        if(type < 3)
            src_bvectors[index][type] = -src_bvectors[index][type];
        else
            std::swap(src_bvectors[index][type-3],src_bvectors[index][(type-2)%3]);
    }
    if(type >= 3)
    {
        std::swap(voxel.vs[type-3],voxel.vs[(type-2)%3]);
        tipl::io::rescale_srow_vs(voxel.trans_to_mni,voxel.vs);
    }
    tipl::flip(dwi,type);
    tipl::flip(voxel.mask,type);
    tipl::progress prog("flip image");
    if(voxel.is_histology)
        tipl::flip(voxel.hist_image,type);
    else
    {
        std::atomic<size_t> p = 0;
        tipl::par_for(src_dwi_data.size(),[&](unsigned int index)
        {
            prog(p++,src_dwi_data.size());
            tipl::flip(src_dwi_data[index],type);
        });
    }
    voxel.dim = voxel.mask.shape();
}

tipl::matrix<3,3,float> get_inv_rotation(const Voxel& voxel,const tipl::transformation_matrix<double>& T)
{
    auto iT = T;
    iT.inverse();
    tipl::affine_param<double> arg(iT.to_affine_param(voxel.dim,voxel.vs,voxel.dim,voxel.vs));
    tipl::matrix<3,3,float> r;
    tipl::rotation_matrix(arg.rotation,r.begin(),tipl::vdim<3>());
    return r;
}
// used in eddy correction for each dwi
void src_data::rotate_one_dwi(unsigned int dwi_index,const tipl::transformation_matrix<double>& T)
{
    tipl::image<3> tmp(voxel.dim);
    tipl::resample<tipl::interpolation::cubic>(src_dwi_data[dwi_index],tmp,T);
    tipl::lower_threshold(tmp,0.0f);
    src_dwi_data[dwi_index].swap(tmp);
    // rotate b-table
    src_bvectors[dwi_index].rotate(get_inv_rotation(voxel,T));
    src_bvectors[dwi_index].normalize();
}

void src_data::rotate(const tipl::shape<3>& new_geo,
                      const tipl::vector<3>& new_vs,
                      const tipl::transformation_matrix<double>& T)
{
    tipl::progress prog("rotating");
    std::atomic<size_t> p = 0;
    tipl::par_for(src_dwi_data.size(),[&](unsigned int index) // not abortable: each old volume is freed once rotated
    {
        prog(p++,src_dwi_data.size());
        tipl::image<3> I(new_geo);
        tipl::resample<tipl::interpolation::cubic>(src_dwi_data[index],I,T);
        tipl::lower_threshold(I,0.0f);
        src_dwi_data[index].swap(I);
    });

    tipl::matrix<3,3,float> r = get_inv_rotation(voxel,T);
    for (auto& vec : src_bvectors)
        {
            vec.rotate(r);
            vec.normalize();
        }
    voxel.dim = new_geo;
    voxel.vs = new_vs;
    voxel.trans_to_mni *= T.to_matrix(); // T maps new voxels to old ones, so new voxel to mm = trans_to_mni*T

    // rotate the mask
    tipl::image<3,unsigned char> mask(voxel.dim);
    tipl::resample<tipl::interpolation::majority>(voxel.mask,mask,T);
    mask.swap(voxel.mask);
    update_dwi_sum();

}
void src_data::resample(const tipl::vector<3>& new_vs)
{
    if(voxel.vs == new_vs)
        return;
    tipl::shape<3> new_geo(uint32_t(std::ceil(float(voxel.dim.width())*voxel.vs[0]/new_vs[0])),
                              uint32_t(std::ceil(float(voxel.dim.height())*voxel.vs[1]/new_vs[1])),
                              uint32_t(std::ceil(float(voxel.dim.depth())*voxel.vs[2]/new_vs[2])));
    tipl::image<3> J(new_geo);
    if(J.empty())
        return;
    tipl::transformation_matrix<double> T;
    T.sr[0] = double(new_vs[0]/voxel.vs[0]);
    T.sr[4] = double(new_vs[1]/voxel.vs[1]);
    T.sr[8] = double(new_vs[2]/voxel.vs[2]);
    rotate(new_geo,new_vs,T);
    std::ostringstream out;
    out << " The images were resampled to " << std::fixed << std::setprecision(2) << new_vs[0];
    if(new_vs[0] == new_vs[1] && new_vs[1] == new_vs[2])
        out << " mm isotropic resolution.";
    else
        out << " x " << new_vs[1] << " x " << new_vs[2] << " mm resolution.";
    voxel.report += out.str();
}
void src_data::smoothing(void)
{
    std::atomic<size_t> p = 0;
    tipl::progress prog("smoothing");
    tipl::par_for(src_dwi_data.size(),[&](unsigned int index)
    {
        prog(p++,src_dwi_data.size());
        tipl::filter::gaussian(src_dwi_data[index]);
    });
    update_dwi_sum();
}
// an optional preprocessing step that stores a balanced scheme as physical signals; otherwise gqi and qsdr balance their own copy of the
// b-table and leave the src unchanged; scheme gives the fold of each shell (BalanceScheme::parse_scheme), empty for the default by b-value
bool src_data::scheme_balance(const std::string& scheme)
{
    Voxel v; // the sorted dwi, first b0, and shells used by gqi reconstruction
    v.method_id = 4;
    v.load_from_src(*this);
    if(v.shell.size() >= 5)
        return error_msg = "cannot apply scheme balance due to many shells",false;

    BalanceScheme b; // v gets the balanced b-table, b.trans the interpolation of the sorted dwi
    b.parse_scheme(scheme,b.fold);
    b.init(v);
    if(b.trans.empty())
        return tipl::out() << "the sampling scheme is already balanced",true;
    size_t old_count = v.dwi_data.size(),new_count = v.bvalues.size();
    tipl::out() << "balance " << old_count << " dwi to " << new_count << " dwi";

    std::vector<tipl::image<3> > balanced_dwi(new_count,tipl::image<3>(voxel.dim));
    tipl::progress prog("scheme balance");
    std::atomic<size_t> p = 0;
    tipl::par_for(voxel.dim.depth(),[&](unsigned int z)
    {
        if(prog.aborted())
            return;
        prog(p++,voxel.dim.depth());
        std::vector<float> old_signal(old_count),new_signal(new_count);
        for(size_t i = z*voxel.dim.plane_size(),end = i+voxel.dim.plane_size();i < end;++i)
        {
            for(size_t j = 0;j < old_count;++j)
                old_signal[j] = v.dwi_data[j][i];
            tipl::mat::vector_product(b.trans.begin(),old_signal.begin(),new_signal.begin(),tipl::shape<2>(new_count,old_count));
            for(size_t j = 0;j < new_count;++j)
                balanced_dwi[j][i] = std::max<float>(0.0f,new_signal[j]);
        }
    });
    if(prog.aborted())
        return error_msg = "scheme balance canceled",false;
    src_dwi_data = std::move(balanced_dwi);
    v.bvalues.swap(src_bvalues);
    v.bvectors.swap(src_bvectors);
    update_dwi_sum();
    voxel.report += " The diffusion sampling scheme was balanced from " + std::to_string(old_count) + " to " + std::to_string(new_count) + " DWI.";
    return true;
}

bool src_data::add_other_image(const std::string& name,const std::filesystem::path& filename)
{
    if(tipl::begins_with(filename.u8string(),{"http","fdh://"}))
    {
        voxel.other_image.push_back(tipl::image<3>());
        voxel.other_image_name.push_back(filename.u8string());
        voxel.other_image_trans.push_back(tipl::transformation_matrix<float>());
        voxel.other_image_voxel_size.push_back(tipl::vector<3>());
        return true;
    }
    tipl::progress prog("add other images");
    tipl::image<3> ref;
    tipl::vector<3> vs;
    tipl::transformation_matrix<float> trans;
    if(!(tipl::io::gz_nifti(filename,std::ios::in) >> ref >> vs
         >> [](const std::string& e){tipl::error() << e;}))
        return error_msg = "not a valid nifti file "+filename.u8string(),false;
    tipl::out() << "add " << filename << " as " << name;

    bool has_registered = false;
    for(unsigned int index = 0;index < voxel.other_image.size();++index)
        if(ref.shape() == voxel.other_image[index].shape())
        {
            trans = voxel.other_image_trans[index];
            has_registered = true;
        }
    if(!has_registered && ref.shape() != voxel.dim)
    {
        tipl::out() << " and register image with DWI." << std::endl;
        trans = tipl::reg::linear<tipl::out>(
                        tipl::reg::make_list(tipl::reg::subject_image_pre(tipl::image<3>(ref))),vs,
                        tipl::reg::make_list(tipl::reg::subject_image_pre(tipl::image<3>(dwi))),voxel.vs,{tipl::reg::rigid_body});
    }
    else {
        if(has_registered)
            tipl::out() << " using previous registration." << std::endl;
        else
            tipl::out() << " treated as DWI space images." << std::endl;
    }
    if(name == "reg")
    {
        voxel.other_modality_subject.swap(ref);
        voxel.other_modality_trans = trans;
        voxel.other_modality_vs = vs;
    }
    else
    {
        voxel.other_image.push_back(std::move(ref));
        voxel.other_image_name.push_back(name);
        trans.inverse();
        voxel.other_image_trans.push_back(trans);
        voxel.other_image_voxel_size.push_back(vs);
    }
    return true;
}
extern std::vector<std::string> template_name_list;
extern std::vector<std::filesystem::path> qa_template_list,iso_template_list;
void match_template_resolution(tipl::image<3>& VG,
                               tipl::vector<3>& VGvs,
                               tipl::image<3>& VF,
                               tipl::vector<3>& VFvs);
// space: a SRC whose dwi sum is the template, the output taking its grid and voxel size (reso: its voxel size); otherwise the MNI template
// at an isotropic reso; convert: also converted to the b-table of space with these target tissue models; one spatial interpolation of the dwi
bool src_data::align_acpc(float reso,const src_data* space,const std::vector<tissue_model>* convert)
{
    tipl::progress prog("align acpc",true);
    std::string msg = space ? " The diffusion MRI data were rigidly aligned to " + space->file_name.filename().u8string() :
                              " The diffusion MRI data were rotated to align with the AC-PC line";
    if(voxel.report.find(msg) != std::string::npos)
    {
        tipl::warning() << (error_msg = "image already aligned...skipping");
        return true;
    }
    if(!tipl::contains(voxel.report,"bias field") && !correct_bias_field())
        return false;
    std::ostringstream out;
    out << msg << " at an isotropic resolution of " << reso << " (mm).";
    tipl::out() << "align ap-pc" << std::endl;

    tipl::image<3> I,J;
    tipl::vector<3> Ivs,Jvs(reso,reso,reso);

    // prepare template images
    if(space)
        I = tipl::image<3>(space->dwi),Ivs = space->voxel.vs;
    else if(!(tipl::io::gz_nifti(iso_template_list[voxel.template_id],std::ios::in) >> Ivs >> I) &&
       !(tipl::io::gz_nifti(qa_template_list[voxel.template_id],std::ios::in) >> Ivs >> I))
        return error_msg = "Failed to load/find MNI template.",false;
    if(reso < Ivs[0])
        return tipl::error() << (error_msg = "invalid resolution"),false;

    // create an isotropic subject image for alignment
    tipl::scale(dwi,J,tipl::v(voxel.vs[0]/reso,voxel.vs[1]/reso,voxel.vs[2]/reso));



    match_template_resolution(I,Ivs,J,Jvs);

    prog(0,3);
    tipl::affine_param<float> arg;
    {
        tipl::progress prog("linear registration");
        arg = tipl::reg::linear<tipl::out>(
                    tipl::reg::make_list(tipl::reg::template_image_pre(tipl::image<3>(I))),Ivs,
                    tipl::reg::make_list(tipl::reg::subject_image_pre(tipl::image<3>(J))),Jvs,{tipl::reg::affine,tipl::reg::mutual_info,tipl::reg::large_bound}) // affine: brain sizes from neonates to adults
                        .to_affine_param(I.shape(),Ivs,J.shape(),Jvs);
        if(prog.aborted())
            return false;
    }

    tipl::out() << arg;
    prog(1,3);
    float r = tipl::correlation(I,tipl::resample<tipl::interpolation::cubic>(J,I.shape(),
                    tipl::transformation_matrix<float>(arg,I.shape(),Ivs,J.shape(),Jvs)));
    tipl::out() << "R2 for ac-pc alignment: " << r*r << std::endl;
    prog(2,3);
    if(r*r < 0.3f)
    {
        error_msg = "Failed to align subject data to template.";
        return false;
    }
    arg.to_rigid(); // rigid output: the rotation nearest the affine fit, the template center kept at the same subject location
    tipl::shape<3> new_geo = space ? space->voxel.dim : tipl::shape<3>(I.width()*Ivs[0]/reso,I.height()*Ivs[1]/reso,I.depth()*Ivs[2]/reso);
    tipl::vector<3> new_vs = space ? space->voxel.vs : tipl::v(reso,reso,reso);
    auto T = tipl::transformation_matrix<float>(arg,new_geo,new_vs,J.shape(),Jvs);

    // handle non isotropic resolution
    if(reso != voxel.vs[0] || reso != voxel.vs[1] || reso != voxel.vs[2])
    {
        tipl::transformation_matrix<double> T2;
        T2.sr[0] = double(reso/voxel.vs[0]);
        T2.sr[4] = double(reso/voxel.vs[1]);
        T2.sr[8] = double(reso/voxel.vs[2]);
        T.accumulate(T2);
    }
    if(convert) // the b-vectors of space turned to this frame, converted here, and turned back exactly by rotate
    {
        auto r = get_inv_rotation(voxel,T);
        r.inv();
        auto bvectors = space->src_bvectors;
        for(auto& each : bvectors)
            each.rotate(r);
        if(!convert_b_table(space->src_bvalues,bvectors,*convert))
            return false;
    }
    rotate(new_geo,new_vs,T);
    if(space)
        voxel.trans_to_mni = space->voxel.trans_to_mni;
    voxel.report += out.str();
    return true;
}


bool estimate_bias_field(const tipl::image<3>& I,tipl::image<3>& log_bias_field,const tipl::vector<3>& vs)
{
    const int w = int(I.width()),h = int(I.height()),d = int(I.depth());
    if(w < 2 || h < 2 || d < 2)
        return false;
    const size_t n_vox = I.size(),plane = I.shape().plane_size();
    tipl::progress prog("estimate bias field");
    tipl::vector<3,double> v;
    for(int a = 0;a < 3;++a)
        v[a] = (vs[a] > 0.0f && std::isfinite(vs[a])) ? double(vs[a]) : 1.0;

    // 1) corner-based air threshold and multithreaded foreground bounding box
    size_t step = std::max<size_t>(1,n_vox/50000);
    while(step > 1 && std::gcd(step,plane) > 1)
        ++step;
    std::vector<double> pos;
    pos.reserve(65536);
    for(size_t i = 0;i < n_vox;i += step)
        if(std::isfinite(I[i]) && I[i] > 0.0f)
            pos.push_back(double(I[i]));
    if(pos.empty() && step > 1)
        for(size_t i = 0;i < n_vox;++i)
            if(std::isfinite(I[i]) && I[i] > 0.0f)
                pos.push_back(double(I[i]));
    if(pos.empty())
        return false;

    double thr = 0.0;
    {
        const int cx = std::max(2,w/10),cy = std::max(2,h/10),cz = std::max(2,d/10);
        size_t corner_total = size_t(8)*cx*cy*cz;
        std::vector<double> cpos;
        cpos.reserve(corner_total);
        for(int iz = 0;iz < 2;++iz)
        for(int iy = 0;iy < 2;++iy)
        for(int ix = 0;ix < 2;++ix)
        {
            const int zs = iz ? d-cz : 0,ys = iy ? h-cy : 0,xs = ix ? w-cx : 0;
            const float* sz = I.data()+size_t(zs)*plane+size_t(ys)*w+xs;
            for(int z = 0;z < cz;++z,sz += plane)
            {
                const float* sy = sz;
                for(int y = 0;y < cy;++y,sy += w)
                    for(int x = 0;x < cx;++x)
                        if(std::isfinite(sy[x]) && sy[x] > 0.0f)
                            cpos.push_back(double(sy[x]));
            }
        }
        if(cpos.size()*4 >= corner_total && !cpos.empty())
        {
            const double cmed = tipl::median(cpos.begin(),cpos.end());
            const double cmad = 1.4826*tipl::median_absolute_deviation(cpos.begin(),cpos.end(),cmed);
            const double cthr = cmed+3.0*std::max(cmad,0.5*cmed);
            std::vector<double> cand;
            cand.reserve(pos.size());
            for(double val : pos)
                if(val > cthr)
                    cand.push_back(val);
            auto& p50_src = cand.size() >= 16 ? cand : pos;
            const double p50 = tipl::median(p50_src.begin(),p50_src.end());
            thr = std::min(cthr,0.25*p50);
        }
    }

    auto is_fg = [&](float val){return std::isfinite(val) && double(val) > thr;};
    tipl::vector<3,int> lo,hi;
    size_t fg_count = 0;
    std::vector<size_t> slice_cnt(d,0);
    std::vector<int> z_xlo(d),z_xhi(d),z_ylo(d),z_yhi(d);
    auto scan_bbox = [&](void)
    {
        tipl::par_for(size_t(d),[&](size_t z)
        {
            int xl = w,xh = -1,yl = h,yh = -1;
            size_t cnt = 0;
            const float* row = I.data()+z*plane;
            for(int y = 0;y < h;++y,row += w)
                for(int x = 0;x < w;++x)
                    if(is_fg(row[x]))
                    {
                        ++cnt;
                        if(x < xl) xl = x;
                        if(x > xh) xh = x;
                        if(y < yl) yl = y;
                        if(y > yh) yh = y;
                    }
            slice_cnt[z] = cnt;
            z_xlo[z] = xl;z_xhi[z] = xh;
            z_ylo[z] = yl;z_yhi[z] = yh;
        });
        fg_count = 0;
        lo = tipl::vector<3,int>(w,h,d);
        hi = tipl::vector<3,int>(-1,-1,-1);
        for(int z = 0;z < d;++z)
            if(slice_cnt[z])
            {
                fg_count += slice_cnt[z];
                lo[0] = std::min(lo[0],z_xlo[z]);hi[0] = std::max(hi[0],z_xhi[z]);
                lo[1] = std::min(lo[1],z_ylo[z]);hi[1] = std::max(hi[1],z_yhi[z]);
                lo[2] = std::min(lo[2],z);       hi[2] = std::max(hi[2],z);
            }
    };
    scan_bbox();
    if(fg_count < 64 && thr > 0.0)
    {
        thr = 0.0;
        scan_bbox();
    }
    if(fg_count < 16 || hi[0] < lo[0] || hi[1] < lo[1] || hi[2] < lo[2])
        return false;

    // 2) dimensionless 4-span B-spline setup and occupancy-weighted mean-of-log block pooling
    static constexpr int n_spans = 4,k_max = n_spans+3;
    tipl::vector<3,int> bn,f,pn,sp,k;
    tipl::vector<3,double> L,h_step;
    for(int a = 0;a < 3;++a)
    {
        bn[a] = hi[a]-lo[a]+1;
        f[a] = std::clamp(bn[a]/36,1,8);
        pn[a] = (bn[a]+f[a]-1)/f[a];
        L[a] = std::max(1.0,double(bn[a]-1))*v[a];
    }
    const double Lmax = std::max({L[0],L[1],L[2]});
    for(int a = 0;a < 3;++a)
    {
        sp[a] = std::max(1,int(std::lround(double(n_spans)*L[a]/Lmax)));
        k[a] = sp[a]+3;
        h_step[a] = (L[a]/Lmax)/double(sp[a]);
    }
    const int kx = k[0],ky = k[1],kz = k[2],kxy = kx*ky,kxy2 = kxy*kxy,M = kxy*kz;
    const int pnx = pn[0],pny = pn[1],pnz = pn[2];
    const size_t szM = size_t(M),pnxy = size_t(pnx)*size_t(pny),P = size_t(pnz)*pnxy;

    struct basis1d{int i0;double b[4];};
    auto eval_1d = [&](double coord,int a) -> basis1d
    {
        const double u = bn[a] > 1 ? std::clamp(coord/double(bn[a]-1)*double(sp[a]),0.0,double(sp[a])) : 0.0;
        const int i0 = std::clamp(int(std::floor(u)),0,sp[a]-1);
        const double t = u-double(i0),om = 1.0-t,t2 = t*t,t3 = t2*t;
        return {i0,{om*om*om/6.0,(3.0*t3-6.0*t2+4.0)/6.0,(-3.0*t3+3.0*t2+3.0*t+1.0)/6.0,t3/6.0}};
    };
    std::vector<basis1d> pbx(pnx),pby(pny),pbz(pnz);
    for(int px = 0;px < pnx;++px)
        pbx[px] = eval_1d(0.5*double(px*f[0]+std::min(bn[0],(px+1)*f[0])-1),0);
    for(int py = 0;py < pny;++py)
        pby[py] = eval_1d(0.5*double(py*f[1]+std::min(bn[1],(py+1)*f[1])-1),1);
    for(int pz = 0;pz < pnz;++pz)
        pbz[pz] = eval_1d(0.5*double(pz*f[2]+std::min(bn[2],(pz+1)*f[2])-1),2);

    std::vector<double> grid_val(P,0.0),grid_w(P,0.0);
    tipl::par_for(size_t(pnz),[&](size_t pz)
    {
        const int z0 = lo[2]+int(pz)*f[2],z1 = std::min(hi[2]+1,z0+f[2]);
        const size_t p_slice = pz*pnxy;
        for(int py = 0;py < pny;++py)
        {
            const int y0 = lo[1]+py*f[1],y1 = std::min(hi[1]+1,y0+f[1]);
            const size_t p_row = p_slice+size_t(py)*pnx;
            for(int px = 0;px < pnx;++px)
            {
                const int x0 = lo[0]+px*f[0],x1 = std::min(hi[0]+1,x0+f[0]);
                double sum_val = 0.0;
                size_t cnt = 0;
                for(int z = z0;z < z1;++z)
                {
                    const float* sy = I.data()+size_t(z)*plane+size_t(y0)*w;
                    for(int y = y0;y < y1;++y,sy += w)
                        for(int x = x0;x < x1;++x)
                            if(is_fg(sy[x]))
                            {
                                sum_val += std::log(double(sy[x]));
                                ++cnt;
                            }
                }
                if(cnt > 0)
                {
                    grid_val[p_row+px] = sum_val/double(cnt);
                    grid_w[p_row+px] = double(cnt);
                }
            }
        }
    });

    std::vector<size_t> valid_idx;
    std::vector<double> y_val,w_val;
    valid_idx.reserve(P);
    y_val.reserve(P);
    w_val.reserve(P);
    double w_sum = 0.0;
    for(size_t i = 0;i < P;++i)
        if(grid_w[i] > 0.0)
        {
            valid_idx.push_back(i);
            y_val.push_back(grid_val[i]);
            w_val.push_back(grid_w[i]);
            w_sum += grid_w[i];
        }
    const size_t N = y_val.size();
    if(N < 16 || w_sum <= 0.0)
        return false;

    const double y_med = tipl::median(y_val.cbegin(),y_val.cend());
    tipl::minus_constant(y_val.begin(),y_val.end(),y_med);

    // 3) weighted separable B^T W B + dimensionless Hessian assembly into A, and single Cholesky factorization
    constexpr double lam_n4 = 0.002;
    const double inv_w = 1.0/w_sum;
    std::vector<double> A(szM*szM,0.0),piv(szM);
    std::initializer_list<size_t> mat_dim{szM,szM};
    {
        std::vector<double> Wxy(size_t(pnz)*kxy2,0.0);
        tipl::par_for(size_t(pnz),[&](size_t pz)
        {
            double* Wxy_z = Wxy.data()+pz*kxy2;
            const double* gw_row = grid_w.data()+pz*pnxy;
            for(int py = 0;py < pny;++py,gw_row += pnx)
            {
                double Wx[k_max*k_max] = {};
                for(int px = 0;px < pnx;++px)
                {
                    const double wp = gw_row[px];
                    if(wp == 0.0)
                        continue;
                    const auto& bx = pbx[px];
                    for(int dx = 0;dx < 4;++dx)
                    {
                        const double wb = wp*bx.b[dx];
                        double* wx_row = Wx+size_t(bx.i0+dx)*kx+bx.i0;
                        for(int ddx = dx;ddx < 4;++ddx)
                            wx_row[ddx] += wb*bx.b[ddx];
                    }
                }
                for(int ax = 0;ax < kx;++ax)
                    for(int bx_i = ax+1;bx_i < kx;++bx_i)
                        Wx[bx_i*kx+ax] = Wx[ax*kx+bx_i];
                const auto& by = pby[py];
                for(int dy = 0;dy < 4;++dy)
                {
                    const int ay = by.i0+dy;
                    const double wy = by.b[dy];
                    for(int ddy = dy;ddy < 4;++ddy)
                    {
                        const int by_i = by.i0+ddy;
                        const double wyy = wy*by.b[ddy];
                        double* wxy_base = Wxy_z+size_t(ay)*kxy*kx+size_t(by_i)*kx;
                        for(int ax = 0;ax < kx;++ax)
                        {
                            double* dst = wxy_base+size_t(ax)*kxy;
                            const double* src = Wx+size_t(ax)*kx;
                            for(int bx_i = 0;bx_i < kx;++bx_i)
                                dst[bx_i] += wyy*src[bx_i];
                        }
                    }
                }
            }
            for(int ay = 0;ay < ky;++ay)
                for(int by_i = ay+1;by_i < ky;++by_i)
                    for(int ax = 0;ax < kx;++ax)
                    {
                        const double* src = Wxy_z+size_t(ay*kx+ax)*kxy+size_t(by_i)*kx;
                        double* dst = Wxy_z+size_t(by_i)*kxy*kx+size_t(ay)*kx+ax;
                        for(int bx_i = 0;bx_i < kx;++bx_i)
                            dst[size_t(bx_i)*kxy] = src[bx_i];
                    }
        });
        tipl::par_for(size_t(kz),[&](size_t az_u)
        {
            const int az = int(az_u);
            double* a_z_base = A.data()+size_t(az)*kxy*szM;
            for(int pz = 0;pz < pnz;++pz)
            {
                const auto& bz = pbz[pz];
                const int dz = az-bz.i0;
                if(dz < 0 || dz >= 4)
                    continue;
                const double wz = bz.b[dz];
                const double* wxy_ptr = Wxy.data()+size_t(pz)*kxy2;
                for(int ddz = dz;ddz < 4;++ddz)
                {
                    const double wzz = wz*bz.b[ddz];
                    double* a_blk = a_z_base+size_t(bz.i0+ddz)*kxy;
                    for(int axy = 0;axy < kxy;++axy)
                    {
                        double* a_dst = a_blk+size_t(axy)*szM;
                        const double* src = wxy_ptr+size_t(axy)*kxy;
                        for(int bxy = (ddz == dz ? axy : 0);bxy < kxy;++bxy)
                            a_dst[bxy] += wzz*src[bxy];
                    }
                }
            }
        });
    }
    for(int r = 0;r < M;++r)
    {
        for(int col = r;col < M;++col)
            A[size_t(r)*szM+col] *= inv_w;
        A[size_t(r)*szM+r] += 1e-6;
    }
    {
        const double r_scale = lam_n4*std::pow(1.0/double(n_spans),4.0)/double(M);
        auto cidx = [&](int x,int y,int z){return (z*ky+y)*kx+x;};
        auto add_term = [&](const int id[4],const double cf[4],int len,double scale)
        {
            for(int a = 0;a < len;++a)
            for(int b = a;b < len;++b)
                A[size_t(id[a])*szM+id[b]] += scale*cf[a]*cf[b];
        };
        const double ih2[3] = {1.0/(h_step[0]*h_step[0]),1.0/(h_step[1]*h_step[1]),1.0/(h_step[2]*h_step[2])};
        const double ihxy = 1.0/(h_step[0]*h_step[1]),ihxz = 1.0/(h_step[0]*h_step[2]),ihyz = 1.0/(h_step[1]*h_step[2]);
        for(int z = 0;z < kz;++z)
        for(int y = 0;y < ky;++y)
        for(int x = 0;x < kx;++x)
        {
            if(x+2 < kx){int id[4]={cidx(x,y,z),cidx(x+1,y,z),cidx(x+2,y,z),0};double cf[4]={ih2[0],-2.0*ih2[0],ih2[0],0};add_term(id,cf,3,r_scale);}
            if(y+2 < ky){int id[4]={cidx(x,y,z),cidx(x,y+1,z),cidx(x,y+2,z),0};double cf[4]={ih2[1],-2.0*ih2[1],ih2[1],0};add_term(id,cf,3,r_scale);}
            if(z+2 < kz){int id[4]={cidx(x,y,z),cidx(x,y,z+1),cidx(x,y,z+2),0};double cf[4]={ih2[2],-2.0*ih2[2],ih2[2],0};add_term(id,cf,3,r_scale);}
            if(x+1 < kx && y+1 < ky){int id[4]={cidx(x,y,z),cidx(x+1,y,z),cidx(x,y+1,z),cidx(x+1,y+1,z)};double cf[4]={ihxy,-ihxy,-ihxy,ihxy};add_term(id,cf,4,2.0*r_scale);}
            if(x+1 < kx && z+1 < kz){int id[4]={cidx(x,y,z),cidx(x+1,y,z),cidx(x,y,z+1),cidx(x+1,y,z+1)};double cf[4]={ihxz,-ihxz,-ihxz,ihxz};add_term(id,cf,4,2.0*r_scale);}
            if(y+1 < ky && z+1 < kz){int id[4]={cidx(x,y,z),cidx(x,y+1,z),cidx(x,y,z+1),cidx(x,y+1,z+1)};double cf[4]={ihyz,-ihyz,-ihyz,ihyz};add_term(id,cf,4,2.0*r_scale);}
        }
    }
    if(!tipl::mat::ll_decomposition(A.begin(),piv.begin(),mat_dim))
        return false;

    // 4) serial separable N4 loop (avoids repeated small-grid thread-pool overhead)
    std::vector<double> rxy(size_t(pnz)*kxy),rhs(szM);
    std::vector<double> c(szM),c_total(szM,0.0),bc(N),u(N),u_tmp(N);
    auto eval_samples_diff = [&](const std::vector<double>& c_in)
    {
        for(int pz = 0;pz < pnz;++pz)
        {
            const auto& bz = pbz[pz];
            double cyx[k_max*k_max] = {};
            for(int dz = 0;dz < 4;++dz)
            {
                const double wz = bz.b[dz];
                const double* src = c_in.data()+size_t(bz.i0+dz)*kxy;
                for(int idx = 0;idx < kxy;++idx)
                    cyx[idx] += wz*src[idx];
            }
            const size_t slice_off = size_t(pz)*pnxy;
            for(int py = 0;py < pny;++py)
            {
                const auto& by = pby[py];
                double cx[k_max] = {};
                for(int dy = 0;dy < 4;++dy)
                {
                    const double wy = by.b[dy];
                    const double* src = cyx+size_t(by.i0+dy)*kx;
                    for(int ax = 0;ax < kx;++ax)
                        cx[ax] += wy*src[ax];
                }
                const size_t row_off = slice_off+size_t(py)*pnx;
                for(int px = 0;px < pnx;++px)
                    if(grid_w[row_off+px] > 0.0)
                    {
                        const auto& bx = pbx[px];
                        const double* p = cx+bx.i0;
                        grid_val[row_off+px] = bx.b[0]*p[0]+bx.b[1]*p[1]+bx.b[2]*p[2]+bx.b[3]*p[3];
                    }
            }
        }
        for(size_t i = 0;i < N;++i)
        {
            const double nb = grid_val[valid_idx[i]];
            u_tmp[i] = nb-bc[i];
            bc[i] = nb;
        }
    };

    auto solve_rhs = [&](std::vector<double>& c_out)
    {
        for(int pz = 0;pz < pnz;++pz)
        {
            double* rxy_z = rxy.data()+size_t(pz)*kxy;
            std::fill_n(rxy_z,kxy,0.0);
            const size_t slice_off = size_t(pz)*pnxy;
            for(int py = 0;py < pny;++py)
            {
                const size_t row_off = slice_off+size_t(py)*pnx;
                double rx[k_max] = {};
                for(int px = 0;px < pnx;++px)
                {
                    if(grid_w[row_off+px] <= 0.0)
                        continue;
                    const double val = grid_val[row_off+px];
                    const auto& bx = pbx[px];
                    for(int dx = 0;dx < 4;++dx)
                        rx[bx.i0+dx] += val*bx.b[dx];
                }
                const auto& by = pby[py];
                for(int dy = 0;dy < 4;++dy)
                {
                    const double wy = by.b[dy];
                    double* ry_dst = rxy_z+size_t(by.i0+dy)*kx;
                    for(int ax = 0;ax < kx;++ax)
                        ry_dst[ax] += wy*rx[ax];
                }
            }
        }
        std::fill(rhs.begin(),rhs.end(),0.0);
        for(int az = 0;az < kz;++az)
        {
            double* r_z = rhs.data()+size_t(az)*kxy;
            for(int pz = 0;pz < pnz;++pz)
            {
                const auto& bz = pbz[pz];
                const int dz = az-bz.i0;
                if(dz < 0 || dz >= 4)
                    continue;
                const double wz = bz.b[dz];
                const double* rxy_ptr = rxy.data()+size_t(pz)*kxy;
                for(int axy = 0;axy < kxy;++axy)
                    r_z[axy] += wz*rxy_ptr[axy];
            }
            for(int axy = 0;axy < kxy;++axy)
                r_z[axy] *= inv_w;
        }
        tipl::mat::ll_solve(A.begin(),piv.begin(),rhs.begin(),c_out.begin(),mat_dim);
    };

    constexpr int n_bins = 200,n_pad = 512,pad_off = (n_pad-n_bins)/2,max_iters = 150;
    constexpr double fwhm = 0.25,wiener = 0.01,sigma = fwhm/2.3548200450309493,pi = 3.14159265358979323846;
    constexpr double min_span = double(n_bins-1)*(sigma*3.0348542587702925)/double(pad_off);
    auto fft_512 = [&](double* re,double* im,bool inv)
    {
        for(int i = 1,j = 0;i < n_pad;++i)
        {
            int bit = n_pad >> 1;
            for(;j&bit;bit >>= 1)
                j ^= bit;
            j ^= bit;
            if(i < j)
            {
                std::swap(re[i],re[j]);
                std::swap(im[i],im[j]);
            }
        }
        const double sign = inv ? 2.0*pi : -2.0*pi;
        for(int len = 2;len <= n_pad;len <<= 1)
        {
            const int half = len >> 1;
            const double ang = sign/double(len),w_re = std::cos(ang),w_im = std::sin(ang);
            for(int i = 0;i < n_pad;i += len)
            {
                double cur_re = 1.0,cur_im = 0.0;
                for(int j = 0;j < half;++j)
                {
                    const int i0 = i+j,i1 = i0+half;
                    const double t_re = re[i1]*cur_re-im[i1]*cur_im;
                    const double t_im = re[i1]*cur_im+im[i1]*cur_re;
                    re[i1] = re[i0]-t_re;
                    im[i1] = im[i0]-t_im;
                    re[i0] += t_re;
                    im[i0] += t_im;
                    const double next_re = cur_re*w_re-cur_im*w_im;
                    cur_im = cur_re*w_im+cur_im*w_re;
                    cur_re = next_re;
                }
            }
        }
    };

    const size_t i_lo = size_t(0.005*double(N-1)),i_hi = N-1-i_lo;
    for(int pass = 0;pass < 2;++pass)
    {
        std::fill(c.begin(),c.end(),0.0);
        std::fill(bc.begin(),bc.end(),0.0);
        for(int it = 0;it < max_iters;++it)
        {
            if(!prog(pass*max_iters+it,2*max_iters))
                return false;
            for(size_t i = 0;i < N;++i)
                u[i] = u_tmp[i] = y_val[i]-bc[i];
            std::nth_element(u_tmp.begin(),u_tmp.begin()+i_lo,u_tmp.end());
            const double umin = u_tmp[i_lo];
            std::nth_element(u_tmp.begin()+i_lo+1,u_tmp.begin()+i_hi,u_tmp.end());
            const double umax = u_tmp[i_hi];
            if(umax-umin < 1e-4)
                break;

            const double mid = 0.5*(umin+umax),half_span = 0.5*std::max(umax-umin,min_span);
            const double h_lo = mid-half_span,du = (2.0*half_span)/double(n_bins-1),inv_du = 1.0/du;
            double re[n_pad] = {},im[n_pad] = {},F[n_pad/2+1];
            for(size_t i = 0;i < N;++i)
            {
                const double ui = u[i];
                if(ui < umin || ui > umax)
                    continue;
                const double pos = std::clamp((ui-h_lo)*inv_du,0.0,double(n_bins-1));
                const int idx = std::min(int(pos),n_bins-2);
                const double frac = pos-double(idx),wi = w_val[i];
                re[pad_off+idx] += wi*(1.0-frac);
                re[pad_off+idx+1] += wi*frac;
            }
            fft_512(re,im,false);
            const double f_scale = -2.0*std::pow(pi*sigma/(double(n_pad)*du),2.0);
            for(int k = 0;k <= n_pad/2;++k)
                F[k] = std::exp(f_scale*double(k*k));
            for(int k = 0;k < n_pad;++k)
            {
                const int kf = k <= n_pad/2 ? k : n_pad-k;
                const double fk = F[kf],g = fk/(fk*fk+wiener);
                re[k] *= g;
                im[k] *= g;
            }
            fft_512(re,im,true);

            // dual-real FFT convolution with even Gaussian kernel F: real=den, imag=num
            for(int k = 0;k < n_pad;++k)
            {
                const double uhat = std::max(re[k],0.0);
                re[k] = uhat;
                im[k] = (h_lo+double(k-pad_off)*du)*uhat;
            }
            fft_512(re,im,false);
            for(int k = 0;k < n_pad;++k)
            {
                const int kf = k <= n_pad/2 ? k : n_pad-k;
                const double fk = F[kf];
                re[k] *= fk;
                im[k] *= fk;
            }
            fft_512(re,im,true);

            double eu[n_bins];
            for(int b = 0;b < n_bins;++b)
            {
                const double den = re[pad_off+b];
                eu[b] = den > 1e-12 ? im[pad_off+b]/den : h_lo+double(b)*du;
            }

            for(size_t i = 0;i < N;++i)
            {
                const double uc = std::clamp(u[i],umin,umax);
                const double pos = std::clamp((uc-h_lo)*inv_du,0.0,double(n_bins-1));
                const int idx = std::min(int(pos),n_bins-2);
                const double frac = pos-double(idx);
                grid_val[valid_idx[i]] = (bc[i]+uc-(eu[idx]*(1.0-frac)+eu[idx+1]*frac))*w_val[i];
            }
            solve_rhs(c);
            for(double val : c)
                if(!std::isfinite(val))
                    return false;
            eval_samples_diff(c);
            if(tipl::standard_deviation(u_tmp) < 5e-4)
                break;
        }
        double bc_mean = 0.0;
        for(size_t i = 0;i < N;++i)
            bc_mean += bc[i]*w_val[i];
        bc_mean *= inv_w;
        for(size_t m = 0;m < szM;++m)
            c_total[m] += c[m]-bc_mean;
        if(pass == 1 || tipl::standard_deviation(bc) <= 0.5)
            break;
        for(size_t i = 0;i < N;++i)
            y_val[i] -= bc[i];
    }

    // 5) separable full-resolution evaluation, foreground zero-mean anchoring, and strict gain clamp
    if(prog.aborted())
        return false;
    c.swap(c_total);

    std::vector<basis1d> tx(w),ty(h),tz(d);
    for(int x = 0;x < w;++x)
        tx[x] = eval_1d(double(x-lo[0]),0);
    for(int y = 0;y < h;++y)
        ty[y] = eval_1d(double(y-lo[1]),1);
    for(int z = 0;z < d;++z)
        tz[z] = eval_1d(double(z-lo[2]),2);

    log_bias_field.resize(I.shape());
    const float max_log = std::log(6.0f);
    std::vector<double> z_sum(d,0.0);
    tipl::par_for(size_t(d),[&](size_t z)
    {
        const auto& pz = tz[z];
        double cyx[k_max*k_max] = {};
        for(int dz = 0;dz < 4;++dz)
        {
            const double wz = pz.b[dz];
            const double* cz = c.data()+size_t(pz.i0+dz)*kxy;
            for(int idx = 0;idx < kxy;++idx)
                cyx[idx] += wz*cz[idx];
        }
        const float* in_y = I.data()+z*plane;
        float* out_y = log_bias_field.data()+z*plane;
        double slice_fg_sum = 0.0;
        for(int y = 0;y < h;++y,in_y += w,out_y += w)
        {
            const auto& py = ty[y];
            double cx[k_max] = {};
            for(int dy = 0;dy < 4;++dy)
            {
                const double wy = py.b[dy];
                const double* src = cyx+size_t(py.i0+dy)*kx;
                for(int ix = 0;ix < kx;++ix)
                    cx[ix] += wy*src[ix];
            }
            for(int x = 0;x < w;++x)
            {
                const auto& px = tx[x];
                const double* p = cx+px.i0;
                const float val = std::clamp(float(px.b[0]*p[0]+px.b[1]*p[1]+px.b[2]*p[2]+px.b[3]*p[3]),-max_log,max_log);
                out_y[x] = val;
                if(is_fg(in_y[x]))
                    slice_fg_sum += double(val);
            }
        }
        z_sum[z] = slice_fg_sum;
    });

    tipl::minus_constant(log_bias_field,float(tipl::sum(z_sum.begin(),z_sum.end())/double(fg_count)));
    tipl::upper_lower_threshold(log_bias_field,-max_log,max_log);
    return true;
}

bool src_data::correct_bias_field(void)
{
    if(tipl::contains(voxel.report,"bias field"))
        return tipl::warning() << "bias field correction has been previously applied",false;
    if(src_dwi_data.empty() || dwi.empty())
        return error_msg = "no dwi data",false;
    // only a default (BAM or Otsu) mask is regenerated after correction; U-Net, template, or user masks are kept
    auto mask = voxel.mask;
    update_mask();
    bool otsu_mask = (mask.shape() == voxel.mask.shape() && std::equal(mask.begin(),mask.end(),voxel.mask.begin()));
    voxel.mask.swap(mask);
    {
        tipl::progress prog("correct bias field");
        tipl::image<3> ref(voxel.dim);
        size_t ref_count = 0;
        for(size_t i = 0;i < src_dwi_data.size();++i)
            if(i < src_bvalues.size() && src_bvalues[i] < 100.0f)
            {
                ref += src_dwi_data[i];
                ++ref_count;
            }
        if(ref_count == 0)
            for(const auto& vol : src_dwi_data)
                ref += vol;

        tipl::image<3> bias_field;
        if(!estimate_bias_field(ref,bias_field,voxel.vs))
        {
            if(tipl::prog_aborted)
                return false;
            return error_msg = "bias field correction cannot be applied to the image",tipl::warning() << error_msg,false;
        }
        if(prog.aborted())
            return false;
        tipl::par_for(bias_field.size(),[&](size_t i){bias_field[i] = std::exp(-bias_field[i]);});
        tipl::out() << "correcting image signals";
        tipl::par_for(src_dwi_data.size(),[&](size_t index)
        {
            src_dwi_data[index] *= bias_field;
        });
        voxel.report += " The bias field was corrected.";
    }
    update_dwi_sum();
    if(otsu_mask)
        update_mask();
    return true;
}
extern bool has_cuda;
extern int gpu_count;
bool src_data::correct_motion(void)
{
    std::string msg = " Motion correction and eddy current correction was conducted with b-table rotated.";
    if(voxel.report.find(msg) != std::string::npos)
        return true;
    std::vector<tipl::affine_param<float> > args(src_bvalues.size());
    {
        tipl::progress prog("apply motion correction...");
        unsigned int p = 0;
        auto I0 = src_dwi_data[0];
        tipl::filter::gaussian(I0);
        tipl::filter::gaussian(I0);

        tipl::par_for(src_bvalues.size(),[&](int i)
        {
            prog(++p,src_bvalues.size());
            if(prog.aborted() || !i)
                return;
            args[i] = args[i-1];
            auto Ii = src_dwi_data[i];
            tipl::filter::gaussian(Ii);
            tipl::filter::gaussian(Ii);
            tipl::reg::linear<tipl::out>(
                        tipl::reg::make_list(tipl::reg::subject_image_pre(tipl::image<3>(I0))),voxel.vs,
                        tipl::reg::make_list(tipl::reg::subject_image_pre(std::move(Ii))),voxel.vs,args[i],
                        {tipl::reg::rigid_body,tipl::reg::mutual_info,tipl::reg::narrow_bound},tipl::prog_aborted);
            tipl::out() << "dwi (" << i+1 << "/" << src_bvalues.size() << ")" <<
                         " shift=" << tipl::vector<3>(args[i].translocation) <<
                         " rotation=" << tipl::vector<3>(args[i].rotation) << std::endl;
        });
        if(prog.aborted())
        {
            error_msg = "aborted";
            return false;
        }
    }


    // get ndc list
    std::vector<tipl::affine_param<float> > new_args(args);

    {
        tipl::progress prog("estimate and registering...");
        unsigned int p = 0;
        tipl::par_for(src_bvalues.size(),[&](int i)
        {
            prog(++p,src_bvalues.size());
            if(prog.aborted() || !i)
                return;
            // get the minimum q space distance
            float min_dis = std::numeric_limits<float>::max();
            std::vector<float> dis_list(src_bvalues.size());
            for(size_t j = 0;j < src_bvalues.size();++j)
            {
                if(j == i)
                    continue;
                tipl::vector<3> v1(src_bvectors[i]),v2(src_bvectors[j]);
                v1 *= std::sqrt(src_bvalues[i]);
                v2 *= std::sqrt(src_bvalues[j]);
                float dis = std::min<float>(float((v1-v2).length()),
                                            float((v1+v2).length()));
                dis_list[j] = dis;
                if(dis < min_dis)
                    min_dis = dis;
            }
            min_dis *= 1.5f;
            tipl::image<3> from(dwi.shape());
            for(size_t j = 0;j < dis_list.size();++j)
            {
                if(j == i)
                    continue;
                if(dis_list[j] <= min_dis)
                {
                    tipl::image<3> from_(dwi.shape());
                    tipl::resample<tipl::interpolation::cubic>(src_dwi_data[j],from_,
                        tipl::transformation_matrix<float>(args[j],voxel.dim,voxel.vs,voxel.dim,voxel.vs));
                    from += from_;
                }
            }
            tipl::filter::gaussian(from);
            tipl::filter::gaussian(from);
            auto Ii = src_dwi_data[i];
            tipl::filter::gaussian(Ii);
            tipl::filter::gaussian(Ii);

            tipl::reg::linear<tipl::out>(
                        tipl::reg::make_list(tipl::reg::subject_image_pre(std::move(from))),voxel.vs,
                        tipl::reg::make_list(tipl::reg::subject_image_pre(std::move(Ii))),voxel.vs,new_args[i],
                        {tipl::reg::rigid_body,tipl::reg::corr,tipl::reg::narrow_bound},tipl::prog_aborted);
            tipl::out() << "dwi (" << i+1 << "/" << src_bvalues.size() << ") = "
                      << " shift=" << tipl::vector<3>(new_args[i].translocation)
                      << " rotation=" << tipl::vector<3>(new_args[i].rotation) << std::endl;

        });

        if(prog.aborted())
        {
            error_msg = "aborted";
            return false;
        }
    }

    {
        tipl::progress prog("estimate and registering...");
        std::atomic<size_t> total = 0;
        tipl::par_for(src_bvalues.size(),[&](size_t i)
        {
            prog(total++,src_bvalues.size());
            rotate_one_dwi(i,tipl::transformation_matrix<float>(new_args[i],voxel.dim,voxel.vs,voxel.dim,voxel.vs));
        });
    }
    voxel.report += msg;
    return true;
}

void src_data::crop(tipl::vector<3,int> range_min,tipl::vector<3,int> range_max)
{
    tipl::progress prog("Removing background region");
    std::atomic<size_t> p = 0;
    tipl::out() << "from: " << range_min << " to: " << range_max << std::endl;
    tipl::par_for(src_dwi_data.size(),[&](unsigned int index)
    {
        prog(p++,src_dwi_data.size());
        tipl::crop(src_dwi_data[index],range_min,range_max);
    });
    tipl::crop(voxel.mask,range_min,range_max);
    tipl::crop(dwi,range_min,range_max);
    voxel.dim = voxel.mask.shape();
}
void src_data::trim(size_t border)
{
    tipl::vector<3,int> range_min,range_max;
    tipl::bounding_box(voxel.mask,range_min,range_max);
    if(border)
        for(int d = 0; d < 3;++d)
        {
            range_min[d] = std::max<int>(0,range_min[d] - int(border));
            range_max[d] = std::min<int>(range_max[d] + border,voxel.dim[d]);
        }
    crop(range_min,range_max);
}

float interpo_pos(float v1,float v2,float u1,float u2)
{
    float w = (u2-u1-v2+v1);
    return std::max<float>(0.0,std::min<float>(1.0,w == 0.0f? 0:(v1-u1)/w));
}

bool src_data::read_b0(std::vector<tipl::image<3> >& b0) const
{
    for(size_t index = 0;index < src_bvalues.size();++index)
        if(src_bvalues[index] == 0.0f)
            b0.push_back(src_dwi_data[index]);

    if(b0.empty())
    {
        error_msg = "No b0 found in DWI data";
        return false;
    }
    return true;
}

tipl::vector<3> phase_direction_at_AP_PA(const tipl::image<3>& v1,const tipl::image<3>& v2)
{
    tipl::vector<3> c;
    tipl::image<2,float> px1,px2,py1,py2;
    tipl::project_x(v1,px1);
    tipl::project_x(v2,px2);
    tipl::project_y(v1,py1);
    tipl::project_y(v2,py2);
    c[0] = float(tipl::correlation(px1.begin(),px1.end(),px2.begin()));
    c[1] = float(tipl::correlation(py1.begin(),py1.end(),py2.begin()));
    tipl::out() << "projected correction: " << c << std::endl;
    return c;
}

#include <QCoreApplication>
#include <QRegularExpression>
#include <QDir>
#include <QtGlobal>
extern bool has_cuda;
bool src_data::run_plugin(std::string exec_name,
                          std::string keyword,
                          size_t total_keyword_count,std::vector<std::string> param,
                          const std::filesystem::path& working_dir,
                          std::filesystem::path exec,
                          std::function<bool(void)> check)
{
    std::filesystem::path plugin_dir = tipl::qt::to_path(QCoreApplication::applicationDirPath())/"plugin";
    #ifndef _WIN32
    std::filesystem::path fsl_path;
    #endif
    // executables tried in order until one exits normally and passes check; an explicit exec has no fallback
    std::vector<std::filesystem::path> exec_list;
    if(!exec.empty())
        exec_list.push_back(exec);
    else
    {
        #ifdef _WIN32
        exec_list.push_back(plugin_dir/(exec_name + ".exe"));
        if(!std::filesystem::exists(exec_list.back()))
            return error_msg = "cannot find plugin: " + exec_list.back().u8string(),false;
        #else
        auto fsl = qEnvironmentVariable("FSLDIR");
        auto fsl_name = (exec_name == "eddy" || exec_name == "eddy_cuda") ? "eddy_cpu" : exec_name;
        if(!fsl.isEmpty() && std::filesystem::exists(tipl::qt::to_path(fsl)/"bin"/fsl_name))
            fsl_path = tipl::qt::to_path(fsl)/"bin";
        else if(std::filesystem::exists(std::filesystem::path("/usr/local/fsl/bin")/fsl_name))
            fsl_path = "/usr/local/fsl/bin";
        else if(std::filesystem::exists(tipl::qt::to_path(QDir::homePath())/"fsl/bin"/fsl_name))
            fsl_path = tipl::qt::to_path(QDir::homePath())/"fsl/bin";
        else
        {
            auto found = QStandardPaths::findExecutable(QString::fromStdString(fsl_name));
            if(!found.isEmpty())
                fsl_path = tipl::qt::to_path(QFileInfo(found).absolutePath());
            else if(std::filesystem::exists(plugin_dir/exec_name))
                fsl_path = plugin_dir;
        }

        if(fsl_path.empty())
            tipl::warning() << "Cannot locate FSL 6.0 or a bundled plugin. Proceeding to call FSL tools via PATH.";

        if(!fsl_path.empty() && (exec_name == "eddy" || exec_name == "eddy_cuda"))
        {
            // eddy_cuda, versioned eddy_cudaX.Y from newest to oldest, then eddy_openmp, eddy_cpu, and eddy
            if(has_cuda)
            {
                if(std::filesystem::exists(fsl_path/"eddy_cuda"))
                    exec_list.push_back(fsl_path/"eddy_cuda");
                auto names = QDir(tipl::qt::to_qstring(fsl_path)).entryList({"eddy_cuda*"},QDir::Files | QDir::Executable);
                std::sort(names.begin(),names.end(),[](const QString& a,const QString& b){return a.mid(9).toFloat() > b.mid(9).toFloat();});
                for(const auto& name : names)
                    if(QRegularExpression(R"(^eddy_cuda[0-9]+(\.[0-9]+)?$)").match(name).hasMatch())
                        exec_list.push_back(fsl_path/tipl::qt::to_path(name));
            }
            for(auto each : {"eddy_openmp","eddy_cpu"})
                if(std::filesystem::exists(fsl_path/each))
                    exec_list.push_back(fsl_path/each);
            exec_list.push_back(fsl_path/"eddy");
        }
        else
            exec_list.push_back(fsl_path/exec_name);
        #endif
    }

    QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
    env.insert("FSLOUTPUTTYPE","NIFTI_GZ");
    #ifndef _WIN32
    if(!fsl_path.empty())
    {
        auto p = tipl::qt::to_qstring(fsl_path);
        env.insert("FSLDIR",tipl::qt::to_qstring(fsl_path == plugin_dir ? fsl_path : fsl_path.parent_path()));
        env.insert("PATH",p + ":" + env.value("PATH"));
    }
    #endif
    tipl::out() << "path: " << working_dir;
    QStringList p;
    for(auto s:param)
    {
        tipl::out() << s;
        p << s.c_str();
    }
    for(const auto& cur_exec : exec_list)
    {
        if(&cur_exec != &exec_list.front())
            tipl::warning() << "trying the next executable after: " << error_msg;
        tipl::out() << "run " << cur_exec;
        QProcess program;
        program.setProcessEnvironment(env);
        program.setWorkingDirectory(tipl::qt::to_qstring(working_dir));
        program.start(tipl::qt::to_qstring(cur_exec),p);
        if(!program.waitForStarted())
        {
            switch(program.error())
            {
            case QProcess::FailedToStart:
                error_msg = exec_name + " failed to start. Either " + exec_name + " is missing, or you have no permission to run it.";
            break;
            case QProcess::Crashed:
                error_msg = exec_name + " crashed some time after starting successfully.";
            break;
            case QProcess::WriteError:
                error_msg = "An error occurred when attempting to write to the process. For example, the process may not be running, or it may have closed its input channel.";
            break;
            case QProcess::ReadError:
                error_msg = "An error occurred when attempting to read from the process. For example, the process may not be running.";
            break;
            default:
                error_msg = program.readAllStandardError().toStdString() + program.readAllStandardOutput().toStdString();
            break;
            }
            continue;
        }
        unsigned int keyword_seen = 0;
        tipl::progress prog("calling external program");
        while(!program.waitForFinished(1000) && !prog.aborted())
        {
            prog(keyword_seen,total_keyword_count);
            QString output = QString::fromLocal8Bit(program.readAllStandardOutput());
            if(output.isEmpty())
                continue;
            if(output.contains(keyword.c_str()))
                ++keyword_seen;
            QStringList output_lines = output.remove('\r').split('\n');
            output_lines.removeAll("");
            for(int i = 0;i+1 < output_lines.size();++i)
                tipl::out() << output_lines[i].toStdString() << std::endl;
            tipl::out() << output_lines.back().toStdString();
            if(keyword_seen >= total_keyword_count)
                ++total_keyword_count;
        }
        if(prog.aborted())
        {
            program.kill();
            error_msg = "process aborted";
            return false;
        }

        if(program.exitStatus() != QProcess::NormalExit || program.exitCode())
        {
            error_msg = program.readAllStandardError().toStdString() + program.readAllStandardOutput().toStdString();
            if(error_msg.empty())
                error_msg = "process failed";
            continue;
        }
        if(check && !check())
        {
            error_msg += " " + cur_exec.filename().u8string() + " terminated prematurely";
            continue;
        }
        tipl::out() << "process completed." << std::endl;
        error_msg.clear();
        return true;
    }
    tipl::error() << error_msg;
    return false;
}

void src_data::setup_topup_eddy_volume(void)
{
    topup_size = voxel.dim;
    // ensure even number in the dimension for topup
    for(int d = 0;d < 3;++d)
        if(topup_size[d] & 1)
            topup_size.set_dim(d,topup_size[d]+1);
    if(rev_pe_src.get())
        rev_pe_src->topup_size = topup_size;
}

bool src_data::generate_topup_b0_acq_files(std::vector<tipl::image<3> >& b0,
                                           std::vector<tipl::image<3> >& rev_b0,
                                           std::filesystem::path& b0_appa_file,
                                           std::string& report)
{
    if(b0.empty() || rev_b0.empty())
    {
        error_msg = "cannot find b0 for topup";
        return false;
    }

    // DSI Studio uses LPS orientation whereas and FSL uses LAS
    // The y direction is flipped
    auto c = phase_direction_at_AP_PA(b0[0], rev_b0[0]);
    if (c[0] == c[1])
    {
        error_msg = "Invalid phase encoding. Please select correct reversed phase encoding b0 file";
        return false;
    }

    bool is_appa = c[0] < c[1];
    if (is_appa)
        goto finish_check;

    // 1. Check filename for explicit AP/PA indicators
    {
        std::string fn = std::filesystem::path(file_name).filename().string();
        if (tipl::contains(fn, {"_ap", "_pa", "_AP", "_PA", "ap_", "pa_", "AP_", "PA_"}))
        {
            tipl::warning() << "found AP or PA in file name, enforcing AP-PA direction";
            is_appa = true;
            goto finish_check;
        }
    }

    // 2. Check sidecar JSON for PhaseEncodingDirection
    {
        std::filesystem::path json_path(file_name);
        json_path.replace_extension(".json");
        QFile input_file(json_path.string().c_str());
        if (input_file.open(QIODevice::ReadOnly | QIODevice::Text))
        {
            tipl::out() << "read json: " << json_path.string();
            auto json_doc = QJsonDocument::fromJson(input_file.readAll());
            if (json_doc.isObject() && json_doc.object().contains("PhaseEncodingDirection"))
            {
                std::string phase_str = json_doc.object()["PhaseEncodingDirection"].toString().toStdString();
                tipl::out() << "PhaseEncodingDirection: " << phase_str;
                if (tipl::contains(phase_str, "j")) // "j" or "j-" indicates AP/PA in BIDS
                    is_appa = true;
            }
            else
                tipl::out() << "json file missing PhaseEncodingDirection";
        }
    }

    finish_check:


    unsigned int phase_dim = (is_appa ? 1 : 0);
    auto c1 = tipl::center_of_mass_weighted(b0[0] > tipl::max_value(b0[0])*0.8f);
    auto c2 = tipl::center_of_mass_weighted(rev_b0[0] > tipl::max_value(rev_b0[0])*0.8f);
    tipl::out() << "source com: " << c1 << std::endl;
    tipl::out() << "rev pe com: " << c2 << std::endl;
    bool phase_dir = c1[phase_dim] > c2[phase_dim];

    std::string acqstr,pe_id;
    {
        std::string acqstr1,acqstr2,pe_id1,pe_id2;
        if(is_appa)
        {
            acqstr1 = "0 -1 0 0.05";
            acqstr2 = "0 1 0 0.05";
            pe_id1 = "AP";
            pe_id2 = "PA";
            if(phase_dir)
                pe_id = "AP_PA";
            else
            {
                acqstr1.swap(acqstr2);
                pe_id1.swap(pe_id2);
                pe_id = "PA_AP";
            }
        }
        else
        {
            acqstr1 = "-1 0 0 0.05";
            acqstr2 = "1 0 0 0.05";
            pe_id1 = "LR";
            pe_id2 = "RL";
            if(phase_dir)
                pe_id = "LR_RL";
            else
            {
                acqstr1.swap(acqstr2);
                pe_id1.swap(pe_id2);
                pe_id = "RL_LR";
            }
        }

        report = " " + std::to_string(b0.size()) + " " + pe_id1 + " encoding and "
                + std::to_string(rev_b0.size()) + " " + pe_id2 + " encoding b0 images were used to estimate susceptibility using FSL topup.";

        acqstr += acqstr1 + "\n";
        acqstr += acqstr2 + "\n";
        acqstr.pop_back();
        for(size_t index = 1;index < b0.size();++index)
            b0[0] += b0[index];
        for(size_t index = 1;index < rev_b0.size();++index)
            rev_b0[0] += rev_b0[index];

        b0.resize(1);
        rev_b0.resize(1);

    }



    tipl::out() << "source and reverse phase encoding: " << pe_id << std::endl;

    {
        tipl::out() << "create acq params at " << acqparam_file() << std::endl;
        if(!tipl::write_text_file(acqparam_file(),acqstr,tipl::error()))
            return false;
        tipl::out() << acqstr << std::flush;
    }


    {
        // allow for more space in the PE direction
        setup_topup_eddy_volume();
        tipl::reshape(b0[0],topup_size);
        tipl::reshape(rev_b0[0],topup_size);
    }

    tipl::out() << "create topup needed b0 nii.gz file from " << pe_id << " b0" << std::endl;
    tipl::image<4,float> buffer(b0[0].shape().expand(2));
    std::copy(b0[0].begin(),b0[0].end(),buffer.begin());
    std::copy(rev_b0[0].begin(),rev_b0[0].end(),buffer.begin() + b0[0].size());
    b0_appa_file = file_name;
    b0_appa_file += ".topup." + pe_id + ".nii.gz";
    return tipl::io::gz_nifti(b0_appa_file,std::ios::out) << voxel.bind(buffer);

}


bool load_bval_bvec(size_t dwi_size,
                    const std::filesystem::path& bval_file_name,std::vector<double>& bval_,
                    const std::filesystem::path& bvec_file_name,std::vector<double>& bvec_,bool flip_by = true);

bool src_data::load_topup_eddy_result(void)
{
    if(!std::filesystem::exists(corrected_file()))
        return error_msg = "cannot find corrected output " + corrected_file().u8string(),false;
    if(!topup_eddy_report.empty())
        tipl::write_text_file(
            corrected_file()+=".report.txt",topup_eddy_report,tipl::error());

    auto bval_file = std::filesystem::path(file_name)+=".bval";
    auto bvec_file = std::filesystem::path(file_name)+=".corrected.eddy_rotated_bvecs";

    if(std::filesystem::exists(bvec_file)) // has eddy
    {
        tipl::out() << "update b-table from eddy output" << std::endl;
        std::vector<double> bval,bvec;
        if(!load_bval_bvec(0,bval_file,bval,bvec_file,bvec))
            return error_msg = "cannot find bval and bvec. please run topup/eddy again",false;
        src_bvalues.resize(bval.size());
        src_bvectors.resize(bval.size());
        std::copy(bval.begin(),bval.end(),src_bvalues.begin());
        for(size_t index = 0,i = 0;i < src_bvalues.size() && index+2 < bvec.size();++i,index += 3)
        {
            src_bvectors[i][0] = float(bvec[index]);
            src_bvectors[i][1] = float(bvec[index+1]);
            src_bvectors[i][2] = float(bvec[index+2]);
        }
    }

    tipl::out() << "load topup/eddy results" << std::endl;
    std::vector<std::shared_ptr<DwiHeader> > dwi_files;
    if(!load_4d_nii(corrected_file(),dwi_files,false,false,error_msg))
        return false;
    src_dwi_data.resize(dwi_files.size());
    src_bvalues.resize(dwi_files.size());
    src_bvectors.resize(dwi_files.size());
    for(size_t index = 0;index < dwi_files.size();++index)
    {
        tipl::reshape(dwi_files[index]->image,voxel.dim);
        src_dwi_data[index].swap(dwi_files[index]->image);
    }

    if(topup_eddy_report.empty())
    {
        std::ifstream file(corrected_file()+=".report.txt");
        topup_eddy_report = std::string((std::istreambuf_iterator<char>(file)),std::istreambuf_iterator<char>());
    }
    voxel.report += topup_eddy_report;
    update_dwi_sum();
    // the mask is regenerated in the corrected space
    if(!mask_from_unet())
    {
        tipl::warning() << error_msg << "; using the DWI-sum mask";
        update_mask();
    }
    apply_mask = true;
    return true;
}

bool src_data::run_applytopup(std::string exec)
{
    tipl::progress prog("run applytopup");
    if(!std::filesystem::exists(topup_result()))
        return error_msg = "applytopup cannot find " + topup_result().u8string(),false;
    if(!save_nii_for_applytopup_or_eddy(false))
        return false;
    std::vector<std::string> param;
    // to use blipup and blipdown, both must have the same DWI count
    if(rev_pe_src.get() && rev_pe_src->src_bvalues.size() == src_bvalues.size())
    {
        if(!rev_pe_src->save_nii_for_applytopup_or_eddy(false))
        {
            error_msg = rev_pe_src->error_msg;
            return false;
        }
        //two full acq of DWI
        param = {
                std::string("--imain=") + std::filesystem::path(temp_nifti()).filename().u8string() +","+
                                          std::filesystem::path(rev_pe_src->temp_nifti()).filename().u8string(),
                std::string("--datain=") + std::filesystem::path(acqparam_file()).filename().u8string(),
                std::string("--topup=") + std::filesystem::path(topup_output()).filename().u8string(),
                std::string("--out=") + std::filesystem::path(corrected_output()).filename().u8string(),
                "--inindex=1,2",
                "--method=jac",
                "--verbose=1"};        
        topup_eddy_report += " FSL's applytopup was used to correct for susceptibility distortion using two DWI dataset acquired at opposite phase encoding directions.";    }
    else
    {
        // one full acq of DWI
        param = {
                std::string("--imain=") + std::filesystem::path(temp_nifti()).filename().u8string(),
                std::string("--datain=") + std::filesystem::path(acqparam_file()).filename().u8string(),
                std::string("--topup=") + std::filesystem::path(topup_output()).filename().u8string(),
                std::string("--out=") + std::filesystem::path(corrected_output()).filename().u8string(),
                "--inindex=1",
                "--method=jac",
                "--verbose=1"};
        topup_eddy_report += " FSL's applytopup was used to correct for susceptibility distortion using DWI acquired from one phase encoding direction.";
    }
    if(!run_plugin("applytopup"," ",10,param,file_name.parent_path(),exec))
        return false;
    if(!load_topup_eddy_result())
    {
        error_msg += " please check if memory is enough to run applytopup";
        return false;
    }
    std::filesystem::remove(temp_nifti());
    if(rev_pe_src.get())
        std::filesystem::remove(std::filesystem::path(rev_pe_src->file_name)+=".nii.gz");
    return true;
}

bool eddy_check_shell(const std::vector<float>& bvalues,std::string& cause)
{
    std::vector<float> shell_bvalue;
    std::vector<size_t> shells;
    shells.push_back(0);
    for (size_t i = 1; i < bvalues.size(); i++)
    {
        size_t j;
        for(j = 0; j < shells.size(); j++)
            if (std::abs(bvalues[shells[j]]-bvalues[i]) < 100)
                break;
        if(j == shells.size())
            shells.push_back(i);
    }

    shell_bvalue.resize(shells.size());
    std::vector<size_t> shell_count(shells.size(),1);
    for(size_t s = 0; s < shells.size(); s++)
    {
        shell_bvalue[s] = bvalues[shells[s]];
        for (size_t i = 0; i < bvalues.size(); i++)
        {
            if (std::abs(bvalues[shells[s]]-bvalues[i]) < 100 && i != shells[s])
            {
                shell_bvalue[s] += bvalues[i];
                shell_count[s]++;
            }
        }
        shell_bvalue[s] /= shell_count[s];
    }

    std::sort(shell_bvalue.begin(),shell_bvalue.end());
    for (unsigned int j = 0; j< shell_bvalue.size(); j++)
    {
        shell_count[j] = 0;
        for (unsigned int i=0; i< bvalues.size(); i++)
            if (std::abs(bvalues[i]-shell_bvalue[j]) <= 100)
                    shell_count[j]++;
    }
    {
        if(shell_bvalue.size() >= 7)
        {
            cause = "too many shells";
            return false;
        }
        auto scans_per_shell = uint32_t((double(bvalues.size() - shell_count[0]) / double(shell_bvalue.size() - 1)) + 0.5);
        if(tipl::max_value(shell_count.begin()+1,shell_count.end()) >= 2 * scans_per_shell)
        {
            cause = "not enough average sampling in the shell";
            return false;
        }
        if(3 * tipl::min_value(shell_count.begin()+1,shell_count.end()) < scans_per_shell)
        {
            cause = "low sampling shell";
            return false;
        }
    }
    return true;
}
bool src_data::run_eddy(std::string exec)
{
    if(voxel.report.find("rotated") != std::string::npos)
    {
        error_msg = "eddy cannot be applied to motion corrected or rotated images";
        return false;
    }
    bool has_topup = std::filesystem::exists(topup_result());
    if(!has_topup)
    {
        tipl::out() << "cannot find topup result: " << topup_result();
        tipl::out() << "run eddy without topup";
        setup_topup_eddy_volume();
        tipl::write_text_file(
            acqparam_file(),std::string("0 -1 0 0.05\n"),tipl::error());
    }
    {
        std::string cause;
        if(!eddy_check_shell(src_bvalues,cause))
            tipl::warning() << "eddy may not work on certain multishell data";
    }
    if(!save_nii_for_applytopup_or_eddy(true))
        return false;

    tipl::progress prog("run eddy");
    auto mask_nifti = std::filesystem::path(file_name)+=".mask.nii.gz";
    auto index_file = std::filesystem::path(file_name)+=".index.txt";
    auto bval_file = std::filesystem::path(file_name)+=".bval";
    auto bvec_file = std::filesystem::path(file_name)+=".bvec";
    {
        // eddy mask: U-Net on the topup-corrected b0 (current b0 without topup), otherwise the current mask
        auto mask = voxel.mask;
        bool unet = false;
        std::vector<std::shared_ptr<DwiHeader> > iout;
        if(!has_topup)
            unet = mask_from_unet();
        else
        if(load_4d_nii(std::filesystem::path(file_name)+=".topup.check_result.nii.gz",iout,false,false,error_msg))
        {
            tipl::reshape(iout[0]->image,voxel.dim);
            unet = mask_from_unet(std::move(iout[0]->image));
        }
        if(!unet)
            tipl::warning() << error_msg << "; using the current mask for eddy";
        tipl::image<3,unsigned char> I(topup_size);
        tipl::reshape(voxel.mask,I);
        // keep the original mask until the corrected data are loaded
        voxel.mask.swap(mask);
        if(!(tipl::io::gz_nifti(mask_nifti,std::ios::out) << voxel.bind(I) << [&](const std::string& e){tipl::error() << (error_msg = e);}))
            return false;
    }

    {
        std::ofstream index_out(index_file),bval_out(bval_file),bvec_out(bvec_file);
        if(!index_out || !bval_out || !bvec_out)
            return error_msg = "cannot write temporary files to "+ file_name.u8string(),false;
        for(size_t i = 0;i < src_bvalues.size();++i)
        {
            index_out << " 1";
            bval_out << src_bvalues[i] << " ";
            bvec_out << src_bvectors[i][0] << " "
                     << -src_bvectors[i][1] << " "
                     << src_bvectors[i][2] << "\n";
        }
        if(rev_pe_src.get())
        {
            for(size_t i = 0;i < rev_pe_src->src_bvalues.size();++i)
            {
                index_out << " 2";
                bval_out << rev_pe_src->src_bvalues[i] << " ";
                bvec_out << rev_pe_src->src_bvectors[i][0] << " "
                         << -rev_pe_src->src_bvectors[i][1] << " "
                         << rev_pe_src->src_bvectors[i][2] << "\n";
            }
        }
    }

    std::vector<std::string> param = {
            std::string("--imain=") + temp_nifti().filename().u8string(),
            std::string("--mask=") + mask_nifti.filename().u8string(),
            std::string("--acqp=") + acqparam_file().filename().u8string(),
            std::string("--index=") + index_file.filename().u8string(),
            std::string("--bvecs=") + bvec_file.filename().u8string(),
            std::string("--bvals=") + bval_file.filename().u8string(),
            std::string("--out=") + corrected_output().filename().u8string(),
            "--verbose=1",
            "--data_is_shelled"
            };
    if(has_topup)
        param.push_back(std::string("--topup=") + std::filesystem::path(topup_output()).filename().u8string());

    topup_eddy_report += " The eddy current distortions of " + std::to_string(src_bvalues.size()) + " DWI";
    if(rev_pe_src.get())
        topup_eddy_report += " and " + std::to_string(rev_pe_src->src_bvalues.size()) + " opposite phase DWI";
    topup_eddy_report += " were corrected using FSL eddy.";
    // each eddy build is accepted only if its result loads, otherwise the next build is tried
    if(!run_plugin(has_cuda ? "eddy_cuda" : "eddy","model",16,param,file_name.parent_path(),exec,
                   [&](void){return load_topup_eddy_result();}))
    {
        if(!has_topup)
            return false;
        return run_applytopup();
    }
    std::filesystem::remove(temp_nifti());
    std::filesystem::remove(mask_nifti);
    return true;
}
std::filesystem::path src_data::find_topup_reverse_pe(void)
{
    tipl::progress prog("searching for opposite direction scans..");
    // locate rsrc.gz file
    auto rev_file_name = tipl::remove_all_suffix(file_name);
    if(std::filesystem::exists(std::filesystem::path(rev_file_name)+=".rz"))
    {
        rev_file_name += ".rz";
        tipl::out() << "reversed pe SRC file found: " << rev_file_name.u8string();
        return rev_file_name;
    }
    if(std::filesystem::exists(std::filesystem::path(rev_file_name)+=".rsrc.gz"))
    {
        rev_file_name += ".rsrc.gz";
        tipl::out() << "reversed pe SRC file found: " << rev_file_name.u8string();
        return rev_file_name;
    }

    // locate reverse pe nifti files
    std::map<float,std::filesystem::path,std::greater<float> > candidates;
    {
        std::vector<tipl::image<3> > b0;
        if(!read_b0(b0))
            return std::string();
        auto searching_path = file_name.parent_path();
        if(searching_path.empty())
            searching_path = std::filesystem::current_path();
        tipl::out() << "searching for *.nii.gz at " << searching_path;
        auto files = tipl::search_files(searching_path.u8string(),"*.nii.gz");
        tipl::out() << files.size() << " candidate files found";

        for(auto file : files)
        {
            // skip those nii files generated for topup or eddy
            if(tipl::contains(file.u8string(),{".src.gz.",".sz."}) ||
               tipl::contains(file.u8string(),std::filesystem::path(file_name).filename().string()))
                continue;
            tipl::out() << "checking " << file;
            tipl::io::gz_nifti nii(file,std::ios::in);
            if(!nii)
            {
                tipl::out() << "cannot open " << file << " " << nii.error_msg;
                continue;
            }
            if(nii.width()*nii.height()*nii.depth() != dwi.size())
            {
                tipl::out() << file << " has a different image size " <<
                               tipl::shape<3>(nii.width(),nii.height(),nii.depth())
                               << ", skipping" << std::endl;
                continue;
            }
            if(nii.dim(4) > 8)
            {
                tipl::out() << file << " is likely non-b0 4d nifti, skipping" << std::endl;
                continue;
            }
            tipl::out() << "candidate found: " << file << std::endl;
            tipl::image<3> b0_op,each;
            if(!(nii >> b0_op))
                continue;
            auto c = phase_direction_at_AP_PA(b0[0],b0_op);
            if(c[0] + c[1] < 1.8f) // 0.9 + 0.9
            {
                tipl::out() << "correlation with b0 is low. skipping...";
                continue;
            }
            if(c[0] == c[1])
            {
                tipl::out() << "not opposite direction image. skipping...";
                continue;
            }
            candidates[std::fabs(c[0]-c[1])] = file;
        }
    }
    if(candidates.empty())
        return std::string();
    tipl::out() << "reverse phase encoding image selected: " << candidates.begin()->second << std::endl;
    return candidates.begin()->second;
}
extern std::string topup_param_file;
bool src_data::get_rev_pe(std::filesystem::path other_src)
{
    if(other_src.empty())
        other_src = find_topup_reverse_pe();
    if(other_src.empty())
        return error_msg = "cannot find rever pe data",false;
    if(!std::filesystem::exists(other_src))
        return error_msg = "find not exist: " + other_src.u8string(),false;
    std::shared_ptr<src_data> src2(new src_data);
    if(!src2->load_from_file(other_src))
        return error_msg = "cannot read " + other_src.u8string(),false;
    if(src2->voxel.dim != voxel.dim)
        return error_msg = "inconsistent image dimension in reverse pe data",false;
    rev_pe_src = src2;
    return true;
}
bool src_data::load_existing_corrections(void)
{
    if(!std::filesystem::exists(corrected_file()))
        return false;
    tipl::out() << "load previous results from " << corrected_file();
    if(load_topup_eddy_result())
        return true;
    tipl::warning() << "failed to load previous results" << error_msg;
    tipl::out() << "run correction from scratch ";
    return false;
}
bool src_data::run_topup(void)
{
    if(voxel.report.find("rotated") != std::string::npos)
    {
        error_msg = "topup cannot be applied to motion corrected or rotated images";
        return false;
    }  
    if(!rev_pe_src.get())
    {
        error_msg = "no reverse pe data for topup";
        return false;
    }
    // run topup
    topup_eddy_report.clear();

    tipl::progress prog("run topup");
    std::string topup_report;
    std::vector<tipl::image<3> > b0,rev_b0;
    if(!rev_pe_src->read_b0(rev_b0))
    {
        error_msg = rev_pe_src->error_msg;
        return false;
    }
    std::filesystem::path b0_appa_file;
    if(!read_b0(b0) || !generate_topup_b0_acq_files(b0,rev_b0,b0_appa_file,topup_report))
        return false;

    std::vector<std::string> param = {
        std::string("--imain=")+b0_appa_file.filename().u8string(),
        std::string("--datain=")+acqparam_file().filename().u8string(),
        std::string("--out=")+topup_output().filename().u8string(),
        std::string("--iout=")+file_name.filename().u8string() + ".topup.check_result",
        "--verbose=1"};

    if(!std::filesystem::exists(topup_param_file))
    {
        tipl::out() << "failed to find topup parameter file at " << topup_param_file;
        tipl::out() << "apply default parameters";
        for(auto each : {
                "--warpres=20,16,14,12,10,6,4,4,4",
                "--subsamp=2,2,2,2,2,1,1,1,1",  // This causes an error in odd number of slices
                "--fwhm=8,6,4,3,3,2,1,0,0",
                "--miter=5,5,5,5,5,10,10,20,20",
                "--lambda=0.005,0.001,0.0001,0.000015,0.000005,0.0000005,0.00000005,0.0000000005,0.00000000001",
                "--estmov=1,1,1,1,1,0,0,0,0",
                "--minmet=0,0,0,0,0,1,1,1,1",
                "--scale=1"})
            param.push_back(each);
    }

    for(const auto& line: tipl::read_text_file(topup_param_file))
    {
        if(!line.empty() && line[0] == '-')
           param.push_back(line);
    }

    if(std::filesystem::exists(topup_result()))
    {
        tipl::out() << "found previous topup output:" << topup_result();
        tipl::out() << "skip topup";
    }
    else
    {
        if(!run_plugin("topup","level",9,param,file_name.parent_path(),std::string()))
            return false;
    }
    topup_eddy_report += topup_report;
    return true;
}


bool download_file(const std::string& url,const std::filesystem::path& local_path,std::string& error_msg,bool check_size);
// the per-voxel mean m and sample variance s2 over the volumes vols, each multiplied by its scale, at the voxels vox
static void shell_moments(const std::vector<tipl::image<3> >& dwi,const std::vector<size_t>& vols,const std::vector<size_t>& vox,
                          const std::vector<float>& scale,std::vector<float>& m,std::vector<float>& s2)
{
    m.resize(vox.size());
    s2.resize(vox.size());
    tipl::par_for(vox.size(),[&](size_t j)
    {
        double sum = 0.0,sum2 = 0.0,n = double(vols.size());
        for(size_t k = 0;k < vols.size();++k)
        {
            double v = dwi[vols[k]][vox[j]]*scale[k];
            sum += v;
            sum2 += v*v;
        }
        double mean = sum/n;
        m[j] = float(mean);
        s2[j] = float(std::max(0.0,(sum2-sum*mean)/double(vols.size()-1)));
    });
}
static float median(std::vector<float> v) // 0 if empty; a copy, as tissue_model::fit passes temporary sets
{
    return tipl::median(v.begin(),v.end());
}
// the threshold of the minimum deviation from median (MDM) split of a 1D set: sorted values and prefix sums give the cost of every split exactly
static float l1_split(std::vector<float> v)
{
    if(v.size() < 2)
        return v.empty() ? 0.0f : v[0];
    std::sort(v.begin(),v.end());
    size_t n = v.size(),best = 1;
    std::vector<double> sum(n+1,0.0);
    for(size_t i = 0;i < n;++i)
        sum[i+1] = sum[i]+v[i];
    double best_cost = std::numeric_limits<double>::max();
    for(size_t k = 1;k < n;++k) // [0,k) and [k,n), each about its median
    {
        size_t l = k/2,r = k+(n-k)/2;
        double cost = (2.0*double(l)-double(k))*v[l]-2.0*sum[l]+sum[k] +
                      (2.0*double(r-k)-double(n-k))*v[r]-2.0*sum[r]+sum[k]+sum[n];
        if(cost < best_cost)
            best_cost = cost,best = k;
    }
    return 0.5f*(v[best-1]+v[best]);
}
// the pure-L1 decoupled WM-first binary MDM tree reference levels of a shell from per-voxel mean m, sample variance s2, and optional b0 S0:
// 1) WM vs non-WM on sig_E, 2) GM vs dark inside non-WM on q_iso, 3) V_iso inside GM on lower sig_E (s_noise, I, S0_iso),
// 4) V_ani inside WM on upper q_ani (A, S0_ani; independent of V_iso) + pure-L1 soft-thresholding s_tilde_A (Eq. 3),
// 5-6) downstream V_water inside dark (B = S_water, S0_water), plus tissue core excess attenuations u_A, u_I (Eq. 5)
void tissue_model::fit(const std::vector<float>& m_all,const std::vector<float>& s2_all,const std::vector<float>& b0_all)
{
    *this = tissue_model();
    has_b0 = !b0_all.empty() && b0_all.size() == m_all.size();
    std::vector<float> w_all = has_b0 ? get_outlier_limited_iso(b0_all.data(),b0_all.size()) : std::vector<float>();
    std::vector<float> m,s2,b0,w0; // w0: the capped 1/S0 (1 without b0)
    for(size_t i = 0;i < m_all.size();++i)
        if(m_all[i] > 0.0f && (!has_b0 || b0_all[i] > 0.0f))
        {
            m.push_back(m_all[i]),s2.push_back(s2_all[i]);
            w0.push_back(has_b0 ? w_all[i] : 1.0f);
            if(has_b0)
                b0.push_back(b0_all[i]);
        }
    if(m.empty())
        return;
    size_t n = m.size();
    auto select = [&](const std::vector<float>& v,auto in) // the values of v at the voxels in a set
    {
        std::vector<float> r;
        for(size_t j = 0;j < n;++j)
            if(in(j))
                r.push_back(v[j]);
        return r;
    };
    // Eq. 2: the S0-normalized directional spread sig_E and the tree indices q_iso, q_ani (without b0: drift correction's index)
    std::vector<float> s(n),sig_E(n),q_iso(m),q_ani(n);
    for(size_t j = 0;j < n;++j)
        s[j] = std::sqrt(s2[j]);
    float med = median(has_b0 ? b0 : m);
    if(has_b0)
        for(size_t j = 0;j < n;++j)
            sig_E[j] = s[j]*w0[j],q_iso[j] = m[j]/(b0[j]+med),q_ani[j] = s[j]/(b0[j]+med);
    else
    {
        med_mn = med;
        for(size_t j = 0;j < n;++j)
            sig_E[j] = s[j]/(m[j]+med);
        q_ani = sig_E;
    }
    // split 1: anisotropic WM vs the rest on sig_E; split 2: isotropic GM vs dark (CSF and signal void) in the rest on q_iso
    float t_ani = l1_split(sig_E);
    auto ani_set = [&](size_t j){return sig_E[j] > t_ani;};
    t_gm = l1_split(select(q_iso,[&](size_t j){return !ani_set(j);}));
    auto gm_set = [&](size_t j){return !ani_set(j) && q_iso[j] > t_gm;};
    auto dark = [&](size_t j){return !ani_set(j) && q_iso[j] <= t_gm;};
    // split 3: isotropic core V_iso in GM on lower sig_E -> s_noise and I
    t_iso = l1_split(select(sig_E,gm_set));
    auto iso_core = [&](size_t j){return gm_set(j) && sig_E[j] <= t_iso;};
    s_noise = median(select(s,iso_core));
    I = median(select(m,iso_core));
    // split 4: anisotropic core V_ani in WM on upper q_ani (independent of V_iso) -> A and the soft-thresholded spread s_tilde_A (Eq. 3)
    float t_ani_core = l1_split(select(q_ani,ani_set));
    auto ani_core = [&](size_t j){return ani_set(j) && q_ani[j] > t_ani_core;};
    std::vector<float> st_ani;
    for(size_t j = 0;j < n;++j)
        if(ani_core(j))
            st_ani.push_back(std::max(s[j]-s_noise,0.0f)*w0[j]);
    A = median(select(m,ani_core));
    s_tilde_A = std::max(median(st_ani),1e-12f);
    if(!has_b0)
    {
        B = std::max(median(select(m,dark)),1e-3f);
        return;
    }
    // splits 5-6: free-water core V_water, the high-S0 dark voxels of low attenuation (downstream: no feedback into V_ani or V_iso)
    std::vector<float> att(n);
    for(size_t j = 0;j < n;++j)
        att[j] = std::min(m[j]/b0[j],1.0f);
    float t_csf = l1_split(select(b0,dark));
    auto csf_set = [&](size_t j){return dark(j) && b0[j] > t_csf;};
    float t_water = l1_split(select(att,csf_set));
    auto water_core = [&](size_t j){return csf_set(j) && att[j] <= t_water;};
    B = std::max(median(select(m,water_core)),1e-3f); // S_water
    // core b0 levels for the 2x2 linear unmixing (Eq. 4)
    S0_ani = median(select(b0,ani_core));
    S0_iso = median(select(b0,iso_core));
    S0_water = std::max(median(select(b0,water_core)),1e-3f);
    // tissue core excess attenuations (Eq. 5): S0/m = 1+u_A (V_ani) and (1+u_I)^2 (V_iso)
    std::vector<float> ua_vox,ui_vox;
    for(size_t j = 0;j < n;++j)
    {
        float ratio = b0[j]/m[j];
        if(ani_core(j))
            ua_vox.push_back(ratio-1.0f);
        if(iso_core(j))
            ui_vox.push_back(std::sqrt(ratio)-1.0f);
    }
    u_A = median(ua_vox);
    u_I = median(ui_vox);
}
// fits the shell vols of src over its mask, the attenuation from its mean b0 (false: fewer than two dwi, no b0, or no attenuation in a
// core, e.g., a mislabeled b0); with target, out appends the shell converted to the target's attenuation via normalized two-branch
// Gamma shell conversion (gamma=1 shared by anisotropic and free water, gamma=2 isotropic) weighted by (f_ani+f_water, f_iso)/(f_ani+f_iso+f_water)
bool tissue_model::fit(const src_data& src,const std::vector<size_t>& vols,const tissue_model* target,std::vector<tipl::image<3> >* out)
{
    const auto& dwi = src.src_dwi_data;
    std::vector<tipl::image<3> > b0;
    if(vols.size() < 2 || !src.read_b0(b0))
        return false;
    for(size_t i = 1;i < b0.size();++i)
        b0[0] += b0[i];
    b0[0] /= float(b0.size());
    auto vox = tipl::get_sparse_index(src.voxel.mask);
    std::vector<float> m,s2,S0(vox.size()),scale(vols.size(),1.0f); // no volume-wise drift equalization: correct drift beforehand if needed
    shell_moments(dwi,vols,vox,scale,m,s2);
    for(size_t j = 0;j < vox.size();++j)
        S0[j] = b0[0][vox[j]];
    fit(m,s2,S0);
    if(!(u_A > 0.0f && u_I > 0.0f)) // also NaN
        return false;
    if(!target)
        return true;
    auto w = get_outlier_limited_iso(S0.data(),S0.size()); // over the mask, matching fit()
    // both gamma=1 branches scale by the b-ratio, estimated from the anisotropic core: the free-water attenuation is pulled by the CSF
    // noise floor and partial volume (r = 0.72 with b against 0.99 for u_A) and, ex vivo, by a dark boundary rim
    float rA = target->u_A/std::max(u_A,1e-8f),rI = target->u_I/std::max(u_I,1e-8f);
    size_t first = out->size();
    for(auto k : vols) // outside the mask: the unconverted signal
        out->push_back(dwi[k]);
    tipl::par_for(vox.size(),[&](size_t j)
    {
        // Eq. 6c weights normalized by the non-void sum (zero output where it is zero)
        float fA,fI,fW,fVoid;
        unmix(m[j],s2[j],S0[j],w[j],fA,fI,fW,fVoid);
        float fSum = fA+fI+fW,n = fSum > 1e-6f ? 1.0f/fSum : 0.0f;
        for(size_t k = 0;k < vols.size();++k)
        {
            float S = dwi[vols[k]][vox[j]],a = std::clamp(S*w[j],0.0f,1.0f),r = std::sqrt(a),dI = r+rI*(1.0f-r);
            (*out)[first+k][vox[j]] = n*((fA+fW)*S/std::max(a+rA*(1.0f-a),1e-6f) + fI*S/std::max(dI*dI,1e-6f));
        }
    });
    return true;
}
// groups b-values >= 500 into shells, starting a new shell at a b-value more than 100 above the current shell mean
// (DSI: all b-values >= 100 in one shell); gives each DWI's shell (-1 if excluded) and the shell mean b-values and volumes
void group_shells(const std::vector<float>& bvalues,bool dsi,std::vector<int>& shell_id,std::vector<float>& shell_b,std::vector<std::vector<size_t> >& shell_vols)
{
    shell_id.assign(bvalues.size(),-1);
    shell_b.clear();
    shell_vols.clear();
    for(auto i : tipl::arg_sort(bvalues,std::less<float>()))
        if(bvalues[i] >= (dsi ? 100.0f : 500.0f))
        {
            if(shell_b.empty() || (!dsi && bvalues[i]-shell_b.back()/float(shell_vols.back().size()) > 100.0f))
            {
                shell_b.push_back(0.0f);
                shell_vols.emplace_back();
            }
            shell_id[i] = int(shell_b.size())-1;
            shell_b.back() += bvalues[i];
            shell_vols.back().push_back(i);
        }
    for(size_t k = 0;k < shell_b.size();++k)
        shell_b[k] /= float(shell_vols[k].size());
}
// the tissue model of each shell grouped by group_shells (empty if failed: DSI, no shell, no b0, or a shell of one dwi)
static std::vector<tissue_model> fit_shells(src_data& src)
{
    std::vector<int> shell_id;
    std::vector<float> shell_b;
    std::vector<std::vector<size_t> > shell_vols;
    if(is_dsi(src.src_bvalues))
        return src.error_msg = "the tissue model needs shell data, not DSI",std::vector<tissue_model>();
    group_shells(src.src_bvalues,false,shell_id,shell_b,shell_vols);
    std::vector<tissue_model> t(shell_vols.size());
    for(size_t k = 0;k < t.size();++k)
        if(!t[k].fit(src,shell_vols[k]))
            return src.error_msg = "the tissue model needs a b0, at least two dwi per shell, and DWI signals below the b0",std::vector<tissue_model>();
    if(t.empty())
        src.error_msg = "no DWI with b-value >= 500";
    return t;
}
// the voxels whose anisotropic, isotropic, and free-water fractions (BAM) sum above one half, averaged over the valid shells (DSI: the two
// highest-b shell groups; without a valid shell: all DWI as one shell), each shell fitted over the current mask and unmixed over the whole image
bool src_data::mask_from_bam(void)
{
    tipl::progress prog("generate mask from BAM");
    std::vector<tipl::image<3> > b0;
    if(!read_b0(b0))
        return false;
    for(size_t i = 1;i < b0.size();++i)
        b0[0] += b0[i];
    b0[0] /= float(b0.size());

    // 1/b0 capped as in the fit over the mask (over the whole image, the dark background would raise the cap)
    std::vector<float> S0_mask;
    for(auto j : tipl::get_sparse_index(voxel.mask))
        S0_mask.push_back(b0[0][j]);
    float cap = tipl::max_value(get_outlier_limited_iso(S0_mask.data(),S0_mask.size()));
    tipl::image<3> w(voxel.dim);
    for(size_t j = 0;j < w.size();++j)
        if(b0[0][j] > 0.0f)
            w[j] = std::min(1.0f/b0[0][j],cap);

    std::vector<size_t> all(voxel.dim.size());
    std::iota(all.begin(),all.end(),size_t(0));
    tipl::image<3> tissue(voxel.dim);
    size_t valid_shells = 0;
    for(bool dsi : {false,true})
    {
        std::vector<int> shell_id;
        std::vector<float> shell_b;
        std::vector<std::vector<size_t> > shells;
        group_shells(src_bvalues,dsi,shell_id,shell_b,shells);
        if(!dsi && is_dsi(src_bvalues) && shells.size() > 2)
            shells.erase(shells.begin(),shells.end()-2);
        for(const auto& vols : shells)
        {
            tissue_model t;
            std::vector<float> m,s2;
            t.fit(*this,vols); // its return checks u_A and u_I, which unmix does not use
            if(!(t.I > 0.0f && t.s_tilde_A > 0.0f)) // also NaN
                continue;
            ++valid_shells;
            shell_moments(src_dwi_data,vols,all,std::vector<float>(vols.size(),1.0f),m,s2);
            tipl::par_for(all.size(),[&](size_t j)
            {
                float fA,fI,fW,fVoid;
                t.unmix(m[j],s2[j],b0[0][j],w[j],fA,fI,fW,fVoid);
                tissue[j] += 1.0f-fVoid;
            });
        }
        if(valid_shells)
            break;
    }
    if(!valid_shells)
        return error_msg = "the tissue model needs at least two dwi per shell and valid tissue levels",false;
    voxel.mask = tissue > 0.5f*float(valid_shells);
    tipl::morphology::smoothing(voxel.mask);
    tipl::morphology::erosion(voxel.mask); // erosion and dilation around defragment cut thin bridges to non-brain tissue
    tipl::morphology::defragment(voxel.mask);
    tipl::morphology::dilation(voxel.mask);
    tipl::morphology::fill_holes_by_slice(voxel.mask);
    return true;
}
// a preprocessing step for shell data, before scheme balance: within each shell (and the b0s), three passes divide each volume by its
// gain gamma_k, its mean over the isotropic core (tissue_model) relative to the mean of all volumes there, the core recomputed from
// the current iterate S/gamma at each pass
bool src_data::correct_signal_drift(void)
{
    std::vector<int> shell_id;
    std::vector<float> shell_b;
    std::vector<std::vector<size_t> > groups;
    group_shells(src_bvalues,false,shell_id,shell_b,groups);
    groups.emplace_back();
    for(size_t i = 0;i < src_bvalues.size();++i)
        if(src_bvalues[i] == 0.0f)
            groups.back().push_back(i);
    auto vox = tipl::get_sparse_index(voxel.mask);
    std::vector<float> volume_scale(src_bvalues.size(),1.0f); // applied after all groups, so a cancel changes nothing
    tipl::progress prog("signal drift correction");
    for(size_t g = 0;prog(g,groups.size());++g)
    {
        const auto& vols = groups[g];
        if(vols.size() < 2)
            continue;
        std::vector<float> scale(vols.size(),1.0f),m,s2;
        for(int pass = 0;pass < 3;++pass)
        {
            shell_moments(src_dwi_data,vols,vox,scale,m,s2);
            tissue_model t;
            t.fit(m,s2);
            std::vector<double> sum(vols.size());
            size_t n = 0;
            for(size_t j = 0;j < vox.size();++j)
                if(t.in_iso_core(m[j],s2[j]))
                {
                    for(size_t k = 0;k < vols.size();++k)
                        sum[k] += src_dwi_data[vols[k]][vox[j]];
                    ++n;
                }
            if(!n)
                break;
            double mean = tipl::mean(sum);
            for(size_t k = 0;k < vols.size();++k)
                scale[k] = float(mean/sum[k]); // 1/gamma_k
        }
        for(size_t k = 0;k < vols.size();++k)
            volume_scale[vols[k]] = scale[k];
    }
    if(prog.aborted())
        return error_msg = "signal drift correction canceled",false;
    for(size_t i = 0;i < src_dwi_data.size();++i)
    {
        tipl::out() << "volume " << i << " gain " << 1.0f/volume_scale[i];
        src_dwi_data[i] *= volume_scale[i];
    }
    update_dwi_sum();
    voxel.report += " The signal drift was corrected by normalizing each volume to the isotropic core signal of its shell.";
    return true;
}
bool src_data::regenerate_b_table(std::filesystem::path reference_file)
{
    tipl::progress prog("regenerate b-table",true);
    src_data reference;
    std::vector<tipl::image<3> > b0,reference_b0;
    bool dsi = is_dsi(src_bvalues); // every DWI then matches the whole reference grid, so the reference must be DSI too
    if(reference_file.empty()) // the current template's reference, released as data-others/atlas/<template>/<template>.sz and cached in the temp folder
    {
        if(dsi)
            return error_msg = "a DSI SRC needs an explicit DSI reference SRC: the template's reference is multishell",false;
        const auto& name = template_name_list[voxel.template_id];
        const std::string url = "fdh://data-others/atlas/" + name + "/" + name + ".sz";
        reference_file = tipl::qt::to_path(QStandardPaths::writableLocation(QStandardPaths::TempLocation))/"data-others/atlas"/name/(name+".sz");
        if(!reference.load_from_file(reference_file) || !reference.read_b0(reference_b0)) // missing or invalid cache
        {
            std::error_code ec;
            std::filesystem::remove(reference_file,ec);
            reference_b0.clear();
            if(!download_file(url,reference_file,error_msg,false))
                return error_msg = "cannot download " + url + ": " + error_msg,false;
        }
    }
    if(reference_b0.empty() && (!reference.load_from_file(reference_file) || !reference.read_b0(reference_b0)))
        return error_msg = reference.error_msg,false;
    if(!read_b0(b0))
        return false;
    if(dsi && !is_dsi(reference.src_bvalues))
        return error_msg = "a DSI SRC needs a DSI reference SRC",false;

    // each target shell (b >= 500) takes the reference shell nearest in attenuation (DSI: the one shell), converted to the target's
    // attenuation (DSI: kept as is) and tagged by the target shell, before rotate() resamples it
    std::vector<int> shell_id,ref_shell_id;
    std::vector<float> shell_b,ref_shell_b;
    std::vector<std::vector<size_t> > shell_vols,ref_shell_vols;
    group_shells(src_bvalues,dsi,shell_id,shell_b,shell_vols);
    group_shells(reference.src_bvalues,dsi,ref_shell_id,ref_shell_b,ref_shell_vols);
    if(shell_b.empty())
        return error_msg = "no DWI with b-value >= 500 to regenerate",false;
    if(ref_shell_b.empty())
        return error_msg = "the reference SRC has no DWI with b-value >= 500",false;
    std::vector<tissue_model> t,ref_t;
    if(!dsi && (t = fit_shells(*this)).empty())
        return false;
    if(!dsi && (ref_t = fit_shells(reference)).empty())
        return error_msg = "reference SRC: " + reference.error_msg,false;
    std::vector<tipl::image<3> > dwi;
    std::vector<float> bvalues;
    std::vector<tipl::vector<3,float> > bvectors;
    ref_shell_id.clear();
    for(size_t k = 0;k < shell_b.size();++k)
    {
        size_t r = dsi ? 0 : t[k].nearest(ref_t);
        if(ref_shell_vols[r].size() < 3)
            return error_msg = "the matched reference shell at b=" + std::to_string(int(ref_shell_b[r])) + " has fewer than three DWIs",false;
        tipl::out() << "target shell b=" << shell_b[k] << " (" << shell_vols[k].size() << " dwi) uses reference shell b=" << ref_shell_b[r] << " (" << ref_shell_vols[r].size() << " dwi)";
        if(!dsi)
            ref_t[r].fit(reference,ref_shell_vols[r],&t[k],&dwi);
        for(auto j : ref_shell_vols[r])
        {
            if(dsi) // one shell
                dwi.push_back(std::move(reference.src_dwi_data[j]));
            bvalues.push_back(dsi ? reference.src_bvalues[j] : shell_b[k]);
            bvectors.push_back(reference.src_bvectors[j]);
            ref_shell_id.push_back(int(k));
        }
    }
    reference.src_dwi_data.swap(dwi);
    reference.src_bvalues.swap(bvalues);
    reference.src_bvectors.swap(bvectors);

    // affine b0-to-b0 registration; rotate() then resamples the reference DWIs into this space and rotates its b-vectors
    tipl::reg::mm_reg<tipl::out> reg;
    reg.I[0] = tipl::reg::subject_image_pre(std::move(reference_b0[0]));
    reg.Is = reference.voxel.dim;
    reg.Ivs = reference.voxel.vs;
    reg.IR = reference.voxel.trans_to_mni;
    reg.It[0] = tipl::reg::template_image_pre(std::move(b0[0]));
    reg.Its = voxel.dim;
    reg.Itvs = voxel.vs;
    reg.ItR = voxel.trans_to_mni;
    reg.match_resolution(true);
    reg.linear_reg(tipl::prog_aborted);
    if(prog.aborted())
        return error_msg = "canceled",false;
    if(reg.r[0] < 0.3f)
        tipl::warning() << "poor registration to the reference SRC: r=" << reg.r[0];
    reg.to_I_space(reference.voxel.dim,reference.voxel.trans_to_mni);
    reg.to_It_space(voxel.dim,voxel.trans_to_mni);
    reference.rotate(voxel.dim,voxel.vs,reg.T());
    if(prog.aborted())
        return error_msg = "canceled",false;

    // each DWI (b >= 500) takes the kernel-regression direction of its three best-correlated reference DWIs in the matched shell
    // (DSI: the b-vector of the one best-correlated reference DWI); the b-values are kept
    auto new_bvectors = src_bvectors;
    std::vector<float> best_r(src_bvalues.size());
    std::atomic<bool> failed = false;
    std::atomic<size_t> p = 0;
    tipl::par_for(src_bvalues.size(),[&](size_t i)
    {
        prog(p++,src_bvalues.size());
        if(shell_id[i] < 0)
            return;
        std::pair<float,size_t> best[3] = {{-1.0f,0},{-1.0f,0},{-1.0f,0}};
        for(size_t j = 0;j < reference.src_bvalues.size();++j)
            if(ref_shell_id[j] == shell_id[i])
            {
                std::pair<float,size_t> c(masked_correlation(src_dwi_data[i].data(),reference.src_dwi_data[j].data(),voxel.mask),j);
                for(auto& each : best) // keeps best[] sorted: a larger value displaces the rest down
                    if(c.first > each.first)
                        std::swap(c,each);
            }
        best_r[i] = best[0].first;
        if(dsi)
            return void(new_bvectors[i] = reference.src_bvectors[best[0].second]);
        // correlation as the kernel weight; directions folded into the hemisphere of the best match
        const auto& g0 = reference.src_bvectors[best[0].second];
        tipl::vector<3,float> g;
        for(const auto& [w,j] : best)
            g += reference.src_bvectors[j]*(reference.src_bvectors[j]*g0 < 0.0f ? -std::max(w,0.0f) : std::max(w,0.0f));
        if(g.length() == 0.0)
            return void(failed = true);
        g.normalize();
        new_bvectors[i] = g;
    });
    if(prog.aborted())
        return error_msg = "canceled",false;
    if(failed)
        return error_msg = "cannot estimate one or more b-vectors from the reference SRC",false;
    for(size_t i = 0;i < src_bvalues.size();++i) // quality check: the best correlation with the reference
        if(shell_id[i] >= 0)
            tipl::out() << "dwi " << i << " b=" << src_bvalues[i] << " best r=" << best_r[i];
    src_bvectors.swap(new_bvectors);
    voxel.report += " The b-vectors were regenerated from a reference scan (" + reference_file.filename().u8string() + ").";
    return true;
}
// target_file: a target SRC giving the attenuation, b-values, and directions, or a scheme, e.g. b1000o4,b2000o5, giving the b-value and
// icosahedral directions (5f^2+1) of each shell, the attenuation being this data's own
bool src_data::convert_b_table(const std::filesystem::path& target_file)
{
    std::vector<unsigned short> fold;
    std::vector<float> b;
    if(!std::filesystem::exists(target_file) && BalanceScheme::parse_scheme(target_file.u8string(),fold,&b))
    {
        std::vector<float> bvalues(1); // a b0
        std::vector<tipl::vector<3,float> > bvectors(1);
        for(size_t t = 0;t < fold.size();++t)
        {
            tessellated_icosahedron dir(fold[t]);
            bvalues.resize(bvalues.size()+dir.half_vertices_count,b[t]);
            bvectors.insert(bvectors.end(),dir.vertices.begin(),dir.vertices.begin()+dir.half_vertices_count);
        }
        return convert_b_table(bvalues,bvectors,{});
    }
    src_data target;
    if(!target.load_from_file(target_file))
        return error_msg = target.error_msg,false;
    auto target_t = fit_shells(target);
    if(target_t.empty())
        return error_msg = target.error_msg,false;
    return convert_b_table(target.src_bvalues,target.src_bvectors,target_t);
}
// converts shell DWI to a target b-table (bvalues: recorded, kept in the output and grouped into shells as in group_shells; target:
// the tissue model of each target shell, the recorded b-values of this data unused; empty: the model of this data's shell nearest
// in b, its attenuation scaled to the target b, as the Gamma attenuations u_A and u_I grow linearly with b): each target shell takes the shell of this data
// nearest in attenuation, converted to the target's attenuation and interpolated to the target directions; the other target volumes
// (b < 500) become b0 with the mean b0
bool src_data::convert_b_table(std::vector<float> bvalues,std::vector<tipl::vector<3,float> > bvectors,std::vector<tissue_model> target)
{
    if(!tipl::contains(voxel.report,"bias field") && !correct_bias_field())
        return false;
    tipl::progress prog("convert to b-table",true);
    std::vector<int> shell_id,target_shell_id;
    std::vector<float> shell_b,target_shell_b;
    std::vector<std::vector<size_t> > shell_vols,target_shell_vols;
    group_shells(src_bvalues,false,shell_id,shell_b,shell_vols);
    group_shells(bvalues,false,target_shell_id,target_shell_b,target_shell_vols);
    auto models = fit_shells(*this);
    if(models.empty())
        return false;
    // intensity scaled to the target's anisotropic core b0 (a target SRC only, not a scheme)
    float scale = target.empty() ? 1.0f : target[0].S0_ani/models[target[0].nearest(models)].S0_ani;
    if(target.empty())
        for(auto tb : target_shell_b)
        {
            auto k = std::min_element(shell_b.begin(),shell_b.end(),[&](float x,float y){return std::abs(x-tb) < std::abs(y-tb);})-shell_b.begin();
            target.push_back(models[k]);
            target.back().u_A *= tb/shell_b[k];
            target.back().u_I *= tb/shell_b[k];
        }
    std::vector<tipl::image<3> > b0;
    if(!read_b0(b0))
        return false;
    for(size_t i = 1;i < b0.size();++i)
        b0[0] += b0[i];
    b0[0] /= float(b0.size());

    std::vector<tipl::image<3> > new_dwi(bvalues.size(),b0[0]);
    for(size_t j = 0;j < bvalues.size();++j)
        if(target_shell_id[j] < 0)
            bvalues[j] = 0.0f,bvectors[j] = tipl::vector<3,float>();
    for(size_t t = 0;t < target.size();++t)
    {
        prog(t,target.size());
        auto k = target[t].nearest(models);
        tipl::out() << "target shell b=" << target_shell_b[t] << " (" << target_shell_vols[t].size() << " dwi) from shell b=" << shell_b[k] << " (" << shell_vols[k].size() << " dwi)";
        std::vector<tipl::image<3> > converted;
        std::vector<tipl::vector<3,float> > dirs;
        models[k].fit(*this,shell_vols[k],&target[t],&converted);
        for(auto i : shell_vols[k])
            dirs.push_back(src_bvectors[i]);
        for(auto j : target_shell_vols[t]) // the angular gaussian interpolation of scheme balance
        {
            auto w = shell_weights(dirs,0,uint32_t(dirs.size()),bvectors[j]);
            tipl::par_for(voxel.dim.size(),[&](size_t v)
            {
                double sum = 0.0;
                for(size_t i = 0;i < w.size();++i)
                    sum += w[i]*converted[i][v];
                new_dwi[j][v] = float(sum);
            });
        }
        if(prog.aborted())
            return error_msg = "canceled",false;
    }
    voxel.report += " The DWI were converted to a target b-table by matching the anisotropic and isotropic attenuation of each shell";
    if(scale != 1.0f && scale > 0.0f && std::isfinite(scale))
    {
        for(auto& each : new_dwi)
            each *= scale;
        voxel.report += " and scaling signal intensity to the target anisotropic core";
    }
    voxel.report += ".";
    src_dwi_data.swap(new_dwi);
    src_bvalues.swap(bvalues);
    src_bvectors.swap(bvectors);
    update_dwi_sum();
    return true;
}
// averages QSDR dwi exports (4D nifti with bval/bvec and an mni header) into one SRC: scans with outlying neighboring dwi correlation
// are excluded, and each shell of a scan is interpolated (the angular gaussian of scheme balance) to the b-vectors of the leader,
// the scan with the highest correlation; b0 and other non-shell volumes are averaged in order, and b-values are averaged
bool dwi_average(const std::filesystem::path& out_name,const std::vector<std::filesystem::path>& file_names,std::string& error_msg)
{
    tipl::progress prog("averaging dwi",true);
    src_data avg; // the first scan as the reference, later the leader as the average
    std::vector<std::vector<size_t> > avg_vols;
    auto layout = [](const std::vector<std::vector<size_t> >& vols){std::string s;for(auto& each : vols) s += std::to_string(each.size()) + " ";return s;};
    auto load = [&](src_data& src,size_t i) // returns the dwi in each shell, the non-shell ones last (empty if failed)
    {
        std::vector<int> shell_id;
        std::vector<float> shell_b;
        std::vector<std::vector<size_t> > vols;
        if(!tipl::io::gz_nifti(file_names[i],std::ios::in).is_mni())
            return error_msg = file_names[i].u8string() + " is not a QSDR dwi output in the MNI space",vols;
        if(!src.load_from_file(file_names[i]))
            return error_msg = src.error_msg,vols;
        group_shells(src.src_bvalues,false,shell_id,shell_b,vols);
        vols.emplace_back();
        for(size_t j = 0;j < shell_id.size();++j)
            if(shell_id[j] < 0)
                vols.back().push_back(j);
        if(avg_vols.empty()) // the reference itself
            return vols;
        std::ostringstream out;
        out << file_names[i].filename().u8string() << " differs from " << file_names[0].filename().u8string() << " in ";
        if(src.voxel.dim != avg.voxel.dim)
            out << "dimension: " << src.voxel.dim << " vs " << avg.voxel.dim;
        else if(src.voxel.vs != avg.voxel.vs)
            out << "voxel size: " << src.voxel.vs << " vs " << avg.voxel.vs;
        else if(src.voxel.trans_to_mni != avg.voxel.trans_to_mni)
            out << "srow: " << src.voxel.trans_to_mni << " vs " << avg.voxel.trans_to_mni;
        else if(layout(vols) != layout(avg_vols))
            out << "dwi count per shell (non-shell last): " << layout(vols) << "vs " << layout(avg_vols);
        else
            return vols;
        return error_msg = out.str(),std::vector<std::vector<size_t> >();
    };
    std::vector<float> ndc;
    for(size_t i = 0;prog(i,2*file_names.size()) && i < file_names.size();++i)
    {
        src_data each;
        auto& src = i ? each : avg;
        auto vols = load(src,i);
        if(vols.empty())
            return false;
        if(!i)
            avg_vols.swap(vols);
        ndc.push_back(src.quality_control_neighboring_dwi_corr().second);
        tipl::out() << file_names[i].filename().u8string() << " neighboring dwi correlation: " << ndc.back();
    }
    auto threshold = tipl::outlier_range(ndc.begin(),ndc.end()).first;
    auto leader = tipl::arg_max(ndc);
    tipl::out() << "leader: " << file_names[leader].filename().u8string();
    if(leader && (avg_vols = load(avg,leader)).empty())
        return false;
    size_t n = 1;
    for(size_t i = 0;prog(file_names.size()+i,2*file_names.size()) && i < file_names.size();++i)
    {
        if(i == leader)
            continue;
        if(ndc[i] < threshold)
        {
            tipl::warning() << "excluding outlier " << file_names[i].filename().u8string() << " neighboring dwi correlation: " << ndc[i];
            continue;
        }
        src_data each;
        auto vols = load(each,i);
        if(vols.empty())
            return false;
        for(size_t s = 0;s < vols.size();++s)
        {
            std::vector<tipl::vector<3,float> > dirs;
            for(auto v : vols[s])
                dirs.push_back(each.src_bvectors[v]);
            for(size_t k = 0;k < avg_vols[s].size();++k)
            {
                auto j = avg_vols[s][k];
                std::vector<double> w(dirs.size());
                if(s+1 < vols.size())
                    w = shell_weights(dirs,0,uint32_t(dirs.size()),avg.src_bvectors[j]);
                else
                    w[k] = 1.0; // non-shell volumes pair in order
                for(size_t m = 0;m < w.size();++m)
                    avg.src_bvalues[j] += float(w[m]*each.src_bvalues[vols[s][m]]);
                tipl::par_for(avg.voxel.dim.size(),[&](size_t v)
                {
                    double sum = 0.0;
                    for(size_t m = 0;m < w.size();++m)
                        sum += w[m]*each.src_dwi_data[vols[s][m]][v];
                    avg.src_dwi_data[j][v] += float(sum);
                });
            }
        }
        ++n;
    }
    if(prog.aborted())
        return error_msg = "canceled",false;
    for(size_t j = 0;j < avg.src_bvalues.size();++j)
    {
        avg.src_bvalues[j] /= float(n);
        avg.src_dwi_data[j] /= float(n);
    }
    avg.update_dwi_sum();
    avg.voxel.report += " A group-average DWI was constructed from " + std::to_string(n) + " QSDR DWI outputs (" +
                        std::to_string(file_names.size()-n) + " outliers excluded by neighboring DWI correlation), each interpolated to the b-vectors of the scan with the highest correlation.";
    return avg.save_to_file(out_name) || (error_msg = avg.error_msg,false);
}
// converts each source SRC to the acquisition of a set of target SRC (single or multishell), saved as <source>.matched.sz in out_dir
// (empty: the source folder): targets outside the most common shell configuration or with outlying neighboring dwi correlation are
// ignored (notes: the reason for each target, empty if used); the target b-table takes the b-vectors of the used target with the highest
// correlation and each shell's anisotropic and isotropic attenuation averaged over the used targets; each source is resampled to that
// target's voxel size and converted (align: rigidly aligned to that target's space and converted in one spatial interpolation), and saved
// with that target's recorded b-values; a scheme (e.g. b1000o4,b2000o5) replaces the targets, each source converted in its own space
bool match_btable(const std::vector<std::filesystem::path>& targets,const std::vector<std::filesystem::path>& sources,const std::string& scheme,
                  const std::filesystem::path& out_dir,bool overwrite,bool align,std::vector<std::string>& notes,std::string& error_msg)
{
    notes.assign(targets.size(),std::string());
    if((targets.empty() && scheme.empty()) || sources.empty())
        return error_msg = "please assign the source SRC files and the target SRC files or a scheme",false;
    tipl::progress prog("b-table matching",true);
    std::vector<tissue_model> avg;
    src_data space; // the leading target
    if(scheme.empty())
    {
        std::vector<std::string> config(targets.size());
        std::vector<float> ndc(targets.size());
        std::vector<std::vector<tissue_model> > models(targets.size()); // the tissue model of each shell
        for(size_t i = 0;prog(i,targets.size()+sources.size()) && i < targets.size();++i)
        {
            src_data target;
            if(!target.load_from_file(targets[i]))
                return error_msg = target.error_msg,false;
            std::vector<int> shell_id;
            std::vector<float> shell_b;
            std::vector<std::vector<size_t> > shell_vols;
            group_shells(target.src_bvalues,false,shell_id,shell_b,shell_vols);
            std::ostringstream out; // the acquisition: the dwi count per shell
            out << "dwi per shell";
            for(const auto& each : shell_vols)
                out << " " << each.size();
            out << " and " << std::count(shell_id.begin(),shell_id.end(),-1) << " other volumes";
            config[i] = out.str();
            ndc[i] = target.quality_control_neighboring_dwi_corr().second;
            if((models[i] = fit_shells(target)).empty())
                notes[i] = target.error_msg;
        }
        if(prog.aborted())
            return error_msg = "canceled",false;
        auto common = *std::max_element(config.begin(),config.end(),[&](const auto& l,const auto& r)
                      {return std::count(config.begin(),config.end(),l) < std::count(config.begin(),config.end(),r);});
        std::vector<float> used_ndc;
        for(size_t i = 0;i < targets.size();++i)
            if(notes[i].empty() && config[i] != common)
                notes[i] = config[i] + " (most targets: " + common + ")";
            else if(notes[i].empty())
                used_ndc.push_back(ndc[i]);
        if(used_ndc.empty())
            return error_msg = "no usable target SRC",false;
        auto threshold = tipl::outlier_range(used_ndc.begin(),used_ndc.end()).first;
        size_t leader = 0,n = 0;
        for(size_t i = 0;i < targets.size();++i)
        {
            if(notes[i].empty() && ndc[i] < threshold)
                notes[i] = "outlying neighboring DWI correlation " + std::to_string(ndc[i]);
            if(!notes[i].empty())
            {
                tipl::warning() << "ignoring " << targets[i].filename().u8string() << ": " << notes[i];
                continue;
            }
            if(!n || ndc[i] > ndc[leader])
                leader = i;
            avg.resize(models[i].size());
            for(size_t k = 0;k < avg.size();++k)
                avg[k].u_A += models[i][k].u_A,avg[k].u_I += models[i][k].u_I,avg[k].S0_ani += models[i][k].S0_ani;
            ++n;
        }
        tipl::out() << "the target b-table takes the b-vectors of " << targets[leader].filename().u8string() << " and the attenuation of " << n << " targets";
        for(auto& each : avg)
            each.u_A /= float(n),each.u_I /= float(n),each.S0_ani /= float(n);
        if(!space.load_from_file(targets[leader]))
            return error_msg = space.error_msg,false;
    }

    for(size_t i = 0;prog(targets.size()+i,targets.size()+sources.size()) && i < sources.size();++i)
    {
        auto out_name = (out_dir.empty() ? sources[i].parent_path() : out_dir)/(tipl::remove_all_suffix(sources[i].filename().u8string())+".matched.sz");
        std::filesystem::create_directories(out_name.parent_path());
        if(std::filesystem::exists(out_name) && !overwrite)
        {
            tipl::out() << "skip existing " << out_name.u8string();
            continue;
        }
        src_data source;
        if(!source.load_from_file(sources[i]))
            return error_msg = source.error_msg,false;
        if(!tipl::contains(source.voxel.report,"bias field") && !source.correct_bias_field())
            return error_msg = sources[i].filename().u8string() + ": " + source.error_msg,false;
        if(scheme.empty() && !align)
            source.resample(space.voxel.vs);
        if(!(!scheme.empty() ? source.convert_b_table(scheme) :
             align ? source.align_acpc(space.voxel.vs[0],&space,&avg) :
                     source.convert_b_table(space.src_bvalues,space.src_bvectors,avg)) || !source.save_to_file(out_name))
            return error_msg = sources[i].filename().u8string() + ": " + source.error_msg,false;
    }
    return !prog.aborted() || (error_msg = "canceled",false);
}
std::string src_data::get_report(bool dwi_part_only)
{
    std::vector<float> sorted_bvalues(src_bvalues);
    std::sort(sorted_bvalues.begin(),sorted_bvalues.end());
    unsigned int num_dir = 0;
    for(size_t i = 0;i < src_bvalues.size();++i)
        if(src_bvalues[i] > 50)
            ++num_dir;
    std::ostringstream out;

    std::vector<unsigned int> shell;
    calculate_shell(src_bvalues,shell);
    if(is_dsi(src_bvalues))
    {
        out << "A diffusion spectrum imaging scheme was used, and a total of " << num_dir
            << " diffusion sampling were acquired."
            << " The maximum b-value was " << int(std::round(sorted_bvalues.back())) << " s/mm².";
    }
    else
    if(shell.size() > 1)
    {
        out << "A multishell diffusion scheme was used, and the b-values were ";
        for(unsigned int index = 0;index < shell.size();++index)
        {
            if(index > 0)
            {
                if(index == shell.size()-1)
                    out << " and ";
                else
                    out << " ,";
            }
            out << int(std::round(sorted_bvalues[
                index == shell.size()-1 ? (sorted_bvalues.size()+shell.back())/2 : (shell[index+1] + shell[index])/2]));
        }
        out << " s/mm².";

        out << " The number of diffusion sampling directions were ";
        for(unsigned int index = 0;index < shell.size()-1;++index)
            out << shell[index+1] - shell[index] << (shell.size() == 2 ? " ":", ");
        out << "and " << sorted_bvalues.size()-shell.back() << ", respectively.";
    }
    else
        {
            if(num_dir < 100)
                out << "A DTI diffusion scheme was used, and a total of ";
            else
                out << "A HARDI scheme was used, and a total of ";
            out << num_dir
                << " diffusion sampling directions were acquired."
                << " The b-value was " << sorted_bvalues.back() << " s/mm².";
        }
    if(!dwi_part_only)
        out << " The in-plane resolution was " << std::fixed << std::setprecision(3) << voxel.vs[0] << " mm."
            << " The slice thickness was " << std::fixed << std::setprecision(2) << tipl::max_value(voxel.vs.begin(),voxel.vs.end()) << " mm.";
    return out.str();
}
extern int src_ver;
bool src_data::save_to_file(const std::filesystem::path& filename)
{
    if(src_bvalues.empty())
    {
        error_msg = "no DWI data to save";
        return false;
    }
    tipl::progress prog("saving ",filename.u8string());
    if(tipl::ends_with(filename.u8string(),"nii.gz"))
    {
        tipl::image<4,float> buffer(voxel.dim.expand(src_bvalues.size()));
        tipl::par_for(src_bvalues.size(),[&](size_t index)
        {
            std::copy_n(src_dwi_data[index].begin(),voxel.dim.size(),
                      buffer.begin() + long(index*voxel.dim.size()));
        });
        if(!(tipl::io::gz_nifti(filename,std::ios::out)
             << voxel.bind(buffer)
             << [&](const std::string& e){tipl::error() << (error_msg = e);}))
            return false;
        error_msg = "cannot save bval bvec";
        return save_bval(tipl::remove_all_suffix(filename)+=".bval") &&
               save_bvec(tipl::remove_all_suffix(filename)+=".bvec");
    }
    if(tipl::ends_with(filename.u8string(),{"src.gz",".sz",".rz"}))
    {
        auto temp_file = std::filesystem::path(filename)+=".tmp";
        {
            tipl::io::gz_mat_write mat_writer(temp_file);
            if(!mat_writer)
                return error_msg = "cannot write to a temporary file " + temp_file.u8string(),false;
            mat_writer.write("dimension",voxel.dim);
            mat_writer.write("voxel_size",voxel.vs);
            mat_writer.write("trans",voxel.trans_to_mni);
            mat_writer.write("version",src_ver);
            {
                std::vector<float> b_table;
                for (unsigned int index = 0;index < src_bvalues.size();++index)
                {
                    b_table.push_back(src_bvalues[index]);
                    b_table.push_back(src_bvectors[index][0]);
                    b_table.push_back(src_bvectors[index][1]);
                    b_table.push_back(src_bvectors[index][2]);
                }
                mat_writer.write("b_table",b_table,4);
            }
            if(voxel.mask.empty())
                voxel.mask = dwi > 0;

            if(tipl::ends_with(filename.u8string(),".sz"))
            {
                mat_writer.apply_slope = true;
                mat_writer.apply_mask = apply_mask;
                mat_writer.mask_rows = voxel.dim.plane_size();
                mat_writer.mask_cols = voxel.dim.depth();
                mat_writer.si2vi = tipl::get_sparse_index(voxel.mask);
            }
            if(mat_writer.apply_mask)
            {
                tipl::out() << "store masked DWI signals";
                mat_writer.write("mask",voxel.mask,voxel.dim.plane_size());
            }
            else
                tipl::out() << "store unmasked DWI signals";

            for (unsigned int index = 0;prog(index,src_bvalues.size());++index)
                mat_writer.write<tipl::io::masked_sloped>("image"+std::to_string(index),src_dwi_data[index].data(),
                                                   voxel.dim.plane_size(),voxel.dim.depth());

            mat_writer.write("report",voxel.report + voxel.recon_report.str());
            mat_writer.write("steps",voxel.steps);
            if(voxel.intro.empty() && std::filesystem::exists(std::filesystem::path(filename).parent_path() / "README"))
                load_intro((std::filesystem::path(filename).parent_path() / "README").string());
            mat_writer.write("intro",voxel.intro);
        }
        if(prog.aborted())
            return std::filesystem::remove(temp_file),false;
        if(std::filesystem::exists(filename))
            std::filesystem::remove(filename);
        std::error_code error;
        std::filesystem::rename(temp_file,filename,error);
        if(error)
        {
            error_msg = error.message();
            std::filesystem::remove(temp_file);
            return false;
        }
        return true;
    }
    error_msg = "unsupported file extension";
    return false;
}

void prepare_idx(const std::filesystem::path& file_name,std::shared_ptr<tipl::io::gz_istream> in)
{
    if(file_name.extension() != ".gz" || !std::filesystem::exists(file_name))
        return;
    auto idx_name = file_name;
    idx_name += ".idx";
    {
        if(!in.get())
            in.reset(new tipl::io::gz_istream);
        in->buffer_all = true;
        if(std::filesystem::exists(idx_name) &&
           std::filesystem::last_write_time(idx_name) >
           std::filesystem::last_write_time(file_name))
        {
            tipl::out() << "using index file for accelerated loading: " << idx_name;
            in->load_index(idx_name);
        }
        else
        {
            if(std::filesystem::file_size(file_name) > 134217728) // 128mb
            {
                tipl::out() << "prepare index file for future accelerated loading";
                in->sample_access_point = true;
            }
        }
    }
}
void save_idx(const std::filesystem::path& file_name,std::shared_ptr<tipl::io::gz_istream> in)
{
    if(file_name.extension() != ".gz")
        return;
    auto idx_name = file_name;
    idx_name += ".idx";
    if(in->has_access_points() && in->sample_access_point && !std::filesystem::exists(idx_name))
    {
        tipl::out() << "saving index file for accelerated loading: " << idx_name.filename();
        in->save_index(idx_name);
    }
}
bool src_data::load_from_file(std::vector<std::shared_ptr<DwiHeader> >& dwi_files,bool sort_btable)
{
    if(dwi_files.empty())
    {
        error_msg = "no DWI data";
        return false;
    }
    file_name = dwi_files.front()->file_name;
    if(sort_btable)
        sort_dwi(dwi_files);

    // removing inconsistent dwi
    for(unsigned int index = 0;index < dwi_files.size();++index)
    {
        if(dwi_files[index]->bvalue < 100.0f)
        {
            dwi_files[index]->bvalue = 0.0f;
            dwi_files[index]->bvec = tipl::vector<3>(0.0f,0.0f,0.0f);
        }
        if(dwi_files[index]->image.shape() != dwi_files[0]->image.shape())
        {
            tipl::warning() << " removing inconsistent image dimensions found at dwi " << index
                          << " size=" << dwi_files[index]->image.shape()
                          << " versus " << dwi_files[0]->image.shape();
            dwi_files.erase(dwi_files.begin() + index);
            --index;
        }
    }

    voxel.dim = dwi_files.front()->image.shape();
    voxel.vs = dwi_files.front()->voxel_size;
    voxel.trans_to_mni = dwi_files.front()->trans_to_mni;
    if(voxel.trans_to_mni == tipl::identity_matrix())
        tipl::io::initial_nifti_srow(voxel.trans_to_mni,voxel.dim,voxel.vs);
    src_bvalues.resize(dwi_files.size());
    src_bvectors.resize(dwi_files.size());
    src_dwi_data.resize(dwi_files.size());
    for(size_t i = 0;i < dwi_files.size();++i)
    {
        src_bvalues[i] = dwi_files[i]->bvalue;
        src_bvectors[i] = dwi_files[i]->bvec;
        src_dwi_data[i].swap(dwi_files[i]->image);
    }

    std::future<size_t> detect_future;
    if(!src_bvalues.empty())
    {
        const size_t b0_idx = size_t(std::distance(src_bvalues.begin(),std::min_element(src_bvalues.begin(),src_bvalues.end())));
        image_info::cube_features feat;
        if(image_info::prepare_cube_32(src_dwi_data[b0_idx],voxel.vs,feat))
            detect_future = std::async(std::launch::async,[feat = std::move(feat)]{return image_info::detect_species_cube(feat);});
    }

    voxel.report = dwi_files.front()->report + get_report(!dwi_files.front()->report.empty());
    update_dwi_sum();
    if(dwi_files.front()->mask.empty())
        update_mask();
    else
    {
        voxel.mask = dwi_files.front()->mask;
        apply_mask = true;
    }
    voxel.template_id = detect_future.valid() ? detect_future.get() : 0;
    is_human_data = (voxel.template_id == 0);
    dwi_files.clear();
    return true;
}
bool src_data::load_from_file(const std::vector<std::filesystem::path>& nii_names,bool need_bval_bvec)
{
    std::vector<std::shared_ptr<DwiHeader> > dwi_files;
    for(auto& nii_name : nii_names)
        if(!load_4d_nii(nii_name,dwi_files,true,need_bval_bvec,error_msg))
            tipl::warning() << "skipping " << nii_name << ": " << error_msg;
    return load_from_file(dwi_files,false);
}

QImage read_qimage(QString filename,std::string& error);
tipl::const_pointer_image<3,unsigned char> handle_mask(tipl::io::gz_mat_read& mat_reader);
extern int src_ver;
bool src_data::load_from_file(const std::filesystem::path& dwi_file_name)
{
    auto result = [&](void)->bool
    {
    tipl::progress prog("open ",dwi_file_name.u8string());
    if(voxel.steps.empty())
        voxel.steps = "open=" + dwi_file_name.filename().u8string() + "\n";

    if(!std::filesystem::exists(dwi_file_name))
        return error_msg = "file does not exist: " + dwi_file_name.u8string(),false;

    file_name = dwi_file_name;

    if(dwi_file_name.extension() == ".jpg" || dwi_file_name.extension() == ".tif")
    {
        tipl::image<2,unsigned char> raw;
        {
            QImage fig = read_qimage(tipl::qt::to_qstring(dwi_file_name),error_msg);
            if(fig.isNull())
                return false;
            tipl::out() << "converting to grayscale";
            int pixel_bytes = fig.bytesPerLine()/fig.width();
            raw.resize(tipl::shape<2>(uint32_t(fig.width()),uint32_t(fig.height())));
            tipl::par_for(raw.height(),[&](int y){
                auto line = fig.scanLine(y);
                auto out = raw.begin() + int64_t(y)*raw.width();
                for(int x = 0;x < raw.width();++x,line += pixel_bytes)
                    out[x] = uint8_t(*line);
            });
        }
        tipl::out() << "generating mask";
        auto raw_ = tipl::make_image(raw.data(),tipl::shape<3>(raw.width(),raw.height(),1));
        if(raw.width() > 2048)
        {
            tipl::downsample_with_padding(raw_,dwi);
            while(dwi.width() > 2048)
                tipl::downsample_with_padding(dwi);
        }
        else
            dwi = raw_;

        // increase contrast
        dwi -= 128;
        dwi *= 2;


        voxel.is_histology = true;
        voxel.dim = dwi.shape();
        voxel.vs = {0.05f,0.05f,0.05f};
        tipl::io::initial_nifti_srow(voxel.trans_to_mni,voxel.dim,voxel.vs);
        voxel.hist_image.swap(raw);
        voxel.report = "Histology image was loaded at a size of "
                     + std::to_string(voxel.hist_image.width()) + " by "
                     + std::to_string(voxel.hist_image.height()) + " pixels.";
        tipl::out() << "generating mask";
        tipl::segmentation::otsu(dwi,voxel.mask);
        tipl::morphology::negate(voxel.mask);
        for(int i = 0;i < int(dwi.width()/200);++i)
        {
            auto slice = voxel.mask.slice_at(0);
            tipl::morphology::dilation(slice);
        }
        for(int i = 0;i < int(dwi.width()/200);++i)
        {
            auto slice = voxel.mask.slice_at(0);
            tipl::morphology::erosion(slice);
        }
        tipl::morphology::defragment(voxel.mask);
        tipl::out() << "image file loaded" << std::endl;
        return true;
    }
    if(tipl::ends_with(dwi_file_name.u8string(),".nii.gz"))
    {
        std::vector<std::shared_ptr<DwiHeader> > dwi_files;
        if(!load_4d_nii(dwi_file_name,dwi_files,true,false,error_msg))
            return false;
        return load_from_file(dwi_files,false);
    }
    else
    {
        tipl::io::gz_mat_read mat_reader;
        prepare_idx(dwi_file_name,mat_reader.in);
        if(!mat_reader.load_from_file(dwi_file_name,prog))
            return error_msg = "cannot open file: " + mat_reader.error_msg,false;
        if(prog.aborted())
            return false;
        save_idx(dwi_file_name,mat_reader.in);
        mat_reader.in->close();

        if(!mat_reader.read_pointer("dimension",voxel.dim) ||
           !mat_reader.read_pointer("voxel_size",voxel.vs))
            return error_msg = "incompatible SRC format",false;

        if(!mat_reader.read_pointer("trans",voxel.trans_to_mni))
            tipl::io::initial_nifti_srow(voxel.trans_to_mni,voxel.dim,voxel.vs);
        int this_src_ver(0);
        if(mat_reader.has("version") && (this_src_ver = mat_reader.read_as_value<int>("version")) > src_ver)
            return error_msg = "incompatible SRC format. please update DSI Studio to open this file.",false;
        if(!mat_reader.has("mask"))
            voxel.mask.clear();
        else
        {
            voxel.mask = handle_mask(mat_reader);
            apply_mask = true;
        }
        mat_reader.read("steps",voxel.steps);

        unsigned int row,col;
        const float* table;
        if(!mat_reader.read("b_table",row,col,table))
            return error_msg = "cannot find b_table matrix",false;
        src_bvalues.resize(col);
        src_bvectors.resize(col);
        for(unsigned int index = 0;index < col;++index)
        {
            src_bvalues[index] = table[0];
            src_bvectors[index][0] = table[1];
            src_bvectors[index][1] = table[2];
            src_bvectors[index][2] = table[3];
            src_bvectors[index].normalize();
            table += 4;
        }
        tipl::out() << "src ver: " << this_src_ver << " dim: " << voxel.dim << " vs: " << voxel.vs;
        tipl::out() << "trans: " << voxel.trans_to_mni << " dwi count: " << src_bvalues.size();

        mat_reader.read("report",voxel.report);
        if(!tipl::contains(voxel.report,"b-value"))
            voxel.report += get_report(!voxel.report.empty());

        mat_reader.read("intro",voxel.intro);

        tipl::progress p2("reading data");
        src_dwi_data.resize(src_bvalues.size());
        const size_t b0_idx = src_bvalues.empty() ? 0 : size_t(std::distance(src_bvalues.begin(),std::min_element(src_bvalues.begin(),src_bvalues.end())));
        std::future<std::pair<size_t,image_info_result> > detect_future;
        for(size_t index = 0;p2(index,src_dwi_data.size());++index)
        {
            std::string image_name = "image"+std::to_string(index);
            src_dwi_data[index].resize(voxel.dim);
            if(!mat_reader.read(image_name,src_dwi_data[index].begin(),src_dwi_data[index].end()))
                return error_msg = "cannot read image matrix: " + std::to_string(index),false;
            mat_reader[image_name].data_buf = std::vector<unsigned char>();
            mat_reader[image_name].converted_data_buf = std::vector<unsigned char>();
            if(index == b0_idx)
            {
                image_info::cube_features feat;
                if(image_info::prepare_cube_32(src_dwi_data[b0_idx],voxel.vs,feat))
                {
                    const auto mode = (!tipl::contains("\n"+voxel.steps,"\nflip_") && !tipl::contains("\n"+voxel.steps,"\nswap_")) ?
                                      image_info::animal_24 : image_info::fast_8;
                    detect_future = std::async(std::launch::async,[feat = std::move(feat),mode]
                    {
                        image_info_result info;
                        return std::make_pair(image_info::detect_species_cube(feat,mode == image_info::animal_24 ? &info : nullptr,mode),info);
                    });
                }
            }
        }

        if(prog.aborted())
            return error_msg = "aborted",false;

        update_dwi_sum();
        if(voxel.mask.empty())
            update_mask();
        // .sz only: auto flip/swap animal scans unless steps already contain orientation ops
        image_info_result info;
        if(detect_future.valid())
            std::tie(voxel.template_id,info) = detect_future.get();
        else
            voxel.template_id = 0;
        is_human_data = (voxel.template_id == 0);
        if(info.auto_apply &&
           voxel.template_id < template_name_list.size() &&
           !tipl::begins_with(template_name_list[voxel.template_id],"human"))
        {
            const auto ops = image_info::orientation_cmd(info.rot_idx);
            if(!ops.empty())
            {
                tipl::out() << "auto reorient animal src (" << template_name_list[voxel.template_id] << "): " << ops;
                for(const auto& op : tipl::split(ops,'+'))
                    command({op});
                tipl::io::initial_nifti_srow(voxel.trans_to_mni,voxel.dim,voxel.vs);
            }
        }
    }
    return true;
    }();
    if(result)
    {
        voxel.method_id = 4;
        voxel.dti_ignore_high_b = is_human_data;
        voxel.other_output = "fa,md,rd";
        voxel.param[0] = tipl::max_value(src_bvalues) < 5000.0f ? voxel.param[0] : get_optimal_L();
        voxel.r2_weighted = false;
        if(is_human_data)
        {
            float reso = std::max<float>(voxel.vs[0],voxel.vs[2]);
            voxel.qsdr_reso = reso > 1.75f ? 2.0f : (reso >= 1.5f ? 1.5f : 1.0f);
        }
        else
            voxel.qsdr_reso = voxel.vs[2];
    }
    return result;
}
extern int fib_ver,fixel_ver;
bool src_data::save_fib(void)
{
    check_output_file_name();
    tipl::progress prog("saving",output_file_name.u8string());
    auto tmp_file = std::filesystem::path(output_file_name) += ".tmp";
    tipl::io::gz_mat_write mat_writer(tmp_file);
    if(!mat_writer)
        return error_msg = "cannot write to a temporary file " + tmp_file.u8string(),false;
    if(tipl::ends_with(output_file_name.u8string(),".fz"))
    {
        mat_writer.apply_slope = true;
        mat_writer.apply_mask = true;
        mat_writer.mask_rows = voxel.dim.plane_size();
        mat_writer.mask_cols = voxel.dim.depth();
        mat_writer.si2vi = tipl::get_sparse_index(voxel.mask);
    }
    mat_writer.write("dimension",voxel.dim);
    mat_writer.write("voxel_size",voxel.vs);
    mat_writer.write("trans",voxel.trans_to_mni);       
    mat_writer.write("version",voxel.needs("fixel") ? fixel_ver : fib_ver);
    mat_writer.write("mask",voxel.mask,voxel.dim.plane_size());
    if(voxel.qsdr)
    {
        mat_writer.write("template",template_name_list[voxel.template_id]);
        mat_writer.write("R2",std::vector<float>({voxel.R2}));
    }

    if(!voxel.end(mat_writer))
    {
        mat_writer.close();
        error_msg = "aborted";
        return false;
    }
    if(!voxel.other_image.empty())
    {
        // for htmls
        {
            std::string other_image_text;
            for(unsigned int index = 0;index < voxel.other_image.size();++index)
                if(voxel.other_image[index].empty())
                {
                    other_image_text += voxel.other_image_name[index];
                    other_image_text += ",";
                    continue;
                }
            mat_writer.write("other_images",other_image_text);
        }
        for(unsigned int index = 0;index < voxel.other_image.size();++index)
            if(voxel.other_image[index].shape() == voxel.dim)
                mat_writer.write<tipl::io::masked_sloped>(voxel.other_image_name[index],
                                                          voxel.other_image[index],voxel.dim.plane_size());
    }
    mat_writer.write("report",voxel.report + voxel.recon_report.str());
    mat_writer.write("steps",voxel.steps + voxel.step_report.str() + "recon\n");
    mat_writer.write("intro",voxel.intro);
    mat_writer.close();
    std::error_code error;
    std::filesystem::rename(tmp_file,output_file_name,error);
    if(error)
    {
        error_msg = error.message();
        std::filesystem::remove(tmp_file);
        return false;
    }
    if(!voxel.dwi_output.empty()) // qsdr --other_output=dwi: the src writer saves the template-space dwi with its bval and bvec
    {
        src_data dwi;
        dwi.voxel.dim = voxel.dim;
        dwi.voxel.vs = voxel.vs;
        dwi.voxel.trans_to_mni = voxel.trans_to_mni;
        dwi.voxel.qsdr = true; // the nifti header is marked as mni
        dwi.src_bvalues = voxel.bvalues; // the balanced b-table of BalanceScheme
        dwi.src_bvectors = voxel.bvectors;
        dwi.src_dwi_data.swap(voxel.dwi_output);
        if(!dwi.save_to_file(std::filesystem::path(output_file_name).replace_extension() += "_dwi.nii.gz"))
            return error_msg = dwi.error_msg,false;
    }
    return true;
}

bool src_data::save_nii_for_applytopup_or_eddy(bool include_rev) const
{
    tipl::progress prog("prepare file for topup/eddy");
    tipl::image<4> buffer(topup_size.expand(src_bvalues.size() +
                          uint32_t(rev_pe_src.get() && include_rev ? rev_pe_src->src_bvalues.size():0)));
    if(buffer.empty())
    {
        error_msg = "cannot create trimmed volume for applytopup or eddy";
        return false;
    }
    std::atomic<size_t> p = 0;
    tipl::par_for(src_bvalues.size(),[&](unsigned int index)
    {
        prog(p++,src_bvalues.size());
        auto out = buffer.slice_at(index);
        tipl::reshape(src_dwi_data[index],out);
    });
    if(prog.aborted())
        return false;
    p = 0;
    if(rev_pe_src.get() && include_rev)
        tipl::par_for(rev_pe_src->src_bvalues.size(),[&](unsigned int index)
        {
            prog(p++,rev_pe_src->src_bvalues.size());
            auto out = buffer.slice_at(index+uint32_t(src_bvalues.size()));
            tipl::reshape(rev_pe_src->src_dwi_data[index],out);
        });
    tipl::out() << "store temporary nifti file";
    return tipl::io::gz_nifti(temp_nifti(),std::ios::out)
            << voxel.bind(buffer)
            << [&](const std::string& e){tipl::error() << (error_msg = e);};
}
bool src_data::save_b0_to_nii(const std::filesystem::path& nifti_file_name) const
{
    return tipl::io::gz_nifti(nifti_file_name,std::ios::out) << voxel.bind(src_dwi_data[0]);
}
bool src_data::save_mask_nii(const std::filesystem::path& nifti_file_name) const
{
    return tipl::io::gz_nifti(nifti_file_name,std::ios::out) << voxel.bind(voxel.mask);
}
bool src_data::save_dwi_sum_to_nii(const std::filesystem::path& nifti_file_name) const
{
    return tipl::io::gz_nifti(nifti_file_name,std::ios::out) << voxel.bind(dwi);
}

bool src_data::save_b_table(const std::filesystem::path& file_name) const
{
    std::ofstream out(file_name);
    for(unsigned int index = 0;index < src_bvalues.size();++index)
    {
        out << src_bvalues[index] << " "
            << src_bvectors[index][0] << " "
            << src_bvectors[index][1] << " "
            << src_bvectors[index][2] << std::endl;
    }
    return out.good();
}
bool src_data::save_bval(const std::filesystem::path& file_name) const
{
    std::ofstream out(file_name);
    for(unsigned int index = 0;index < src_bvalues.size();++index)
    {
        if(index)
            out << " ";
        out << src_bvalues[index];
    }
    return out.good();
}
bool src_data::load_bval_or_bvec(const std::filesystem::path& file_name,bool bvec)
{
    std::vector<float> values;
    size_t rows = 0;
    for(const auto& line : tipl::read_text_file(file_name))
    {
        std::istringstream in(line);
        auto size = values.size();
        for(float v;in >> v;)
            values.push_back(v);
        rows += values.size() > size;
    }
    size_t n = src_bvalues.size();
    if(values.size() != (bvec ? 3*n : n))
        return error_msg = "found " + std::to_string(values.size()) + " values in " + file_name.filename().u8string() +
                           " but expected " + std::to_string(bvec ? 3*n : n) + " for " + std::to_string(n) + " DWIs",false;
    if(!bvec)
        return std::copy(values.begin(),values.end(),src_bvalues.begin()),true;
    for(size_t i = 0;i < n;++i) // three rows (FSL) or one row per DWI; y is flipped as in save_bvec
        for(int k = 0;k < 3;++k)
            src_bvectors[i][k] = (k == 1 ? -1.0f : 1.0f)*values[rows == 3 ? k*n+i : i*3+k];
    return true;
}
bool src_data::save_bvec(const std::filesystem::path& file_name) const
{
    std::ofstream out(file_name);
    for(unsigned int index = 0;index < src_bvalues.size();++index)
    {
        out << src_bvectors[index][0] << " "
            << -src_bvectors[index][1] << " "
            << src_bvectors[index][2] << "\n";
    }
    return out.good();
}
