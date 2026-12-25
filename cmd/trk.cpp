#include <iostream>
#include <iterator>
#include <string>
#include <filesystem>
#include "tracking/region/Regions.h"
#include "libs/tracking/tract_model.hpp"
#include "libs/tracking/tracking_thread.hpp"
#include "fib_data.hpp"
#include "mapping/atlas.hpp"
#include "SliceModel.h"
#include "connectometry/group_connectometry_analysis.h"


extern std::vector<std::shared_ptr<CustomSliceModel> > other_slices;
bool get_tract_overlap_statistics(std::shared_ptr<fib_data> handle,
                                  TractModel& tract,
                                  const std::string& atlas_name,
                                  std::string& result);
bool check_other_slices(tipl::program_option<tipl::out>& po,std::shared_ptr<fib_data> handle)
{
    if(!other_slices.empty() || !po.has("other_slices"))
        return true;

    // allow adding other slices for creating new metrics
    if(!handle->db.has_db() && po.has("subject_demo"))
    {
        auto subject_demo = po.get("subject_demo");
        bool found = false;
        if(std::filesystem::exists(subject_demo))
        {
            std::ifstream in(subject_demo);
            std::string line;
            while(std::getline(in,line))
            {
                std::replace(line.begin(),line.end(),',','\t');
                std::istringstream in2(line);
                std::string name;
                if(!(in2 >> name))
                    continue;
                if(po.get("source").find(name) != std::string::npos ||
                   po.get("other_slices").find(name) != std::string::npos)
                {
                    tipl::out() << "found subject's demographics: " << line << std::endl;
                    found = true;
                    std::getline(in2 >> std::ws,handle->db.demo);
                }
            }
            if(!found)
                return tipl::error() << "cannot find subject in " << subject_demo << ". Please make sure that the FIB or NIFTI file name includes subject's id.",false;
        }
        else
            handle->db.demo = subject_demo;
    }

    for(const auto& each : po.get_files("other_slices"))
    {
        tipl::out() << "add slice: " << each;
        auto new_slice = std::make_shared<CustomSliceModel>(handle,each);
        if(!new_slice->load_slices())
            return tipl::error() << new_slice->error_msg,false;
        new_slice->wait();
        other_slices.push_back(new_slice);
    }
    return true;
}
bool get_tract_info(tipl::program_option<tipl::out>& po,std::shared_ptr<fib_data> handle,
                       std::filesystem::path file_name,
                       std::shared_ptr<TractModel> tract_model)
{
    std::istringstream in(po.get("export"));
    std::string cmd;
    while(std::getline(in,cmd,','))
    {
        // track analysis report
        if(cmd.find("report") == 0)
        {
            tipl::error() << "--export=report function is obsolete. please use --profile ";
            return false;
        }

        auto file_name_stat = file_name;
        file_name_stat += "." + cmd;
        // export statistics
        if(tipl::begins_with(cmd,"tdi"))
        {
            float ratio = 1.0f;
            {
                std::string digit(cmd);
                digit.erase(std::remove_if(digit.begin(),digit.end(),[](char ch){return (ch < '0' || ch > '9') && ch != '.';}),digit.end());
                if(!digit.empty())
                    (std::istringstream(digit)) >> ratio;
                tipl::out() << "calculating TDI at x" << ratio << " resolution" << std::endl;
                if(ratio <= 0.0f || !std::isfinite(ratio))
                    return tipl::error() << "invalid TDI resolution ratio",false;
            }

            bool output_color = tipl::contains(cmd,"color"),
                 output_end = tipl::contains(cmd,"end");
            file_name_stat += ".nii.gz";
            tipl::matrix<4,4> to_t1t2,trans_to_mni;
            tipl::shape<3> dim;
            tipl::vector<3,float> vs;
            to_t1t2.identity();
            dim = handle->dim;
            vs = handle->vs;
            trans_to_mni = handle->trans_to_mni;

            if(po.has("ref"))
            {
                auto new_slice = std::make_shared<CustomSliceModel>(handle,po.get("ref"));
                if(!new_slice->load_slices())
                {
                    tipl::error() << new_slice->error_msg << std::endl;
                    return false;
                }
                new_slice->wait();
                dim = new_slice->dim;
                vs = new_slice->vs;
                trans_to_mni = new_slice->trans_to_mni;
                to_t1t2 = new_slice->to_slice;
            }
            else
            {
                if(ratio != 1.0f)
                {
                    to_t1t2[0] = to_t1t2[5] = to_t1t2[10] = ratio;
                    dim = handle->dim*ratio;
                    vs /= ratio;
                    for(auto i : {0,1,2,4,5,6,8,9,10})
                        trans_to_mni[i] /= ratio;
                }
            }
            tipl::out() << "saving " << file_name_stat;
            if(!TractModel::export_tdi(file_name_stat,{tract_model},dim,vs,trans_to_mni,
                                       to_t1t2,output_color,output_end))
                return tipl::error() << "failed to save file. Please check write permission.",false;
            continue;
        }


        if(cmd == "stat")
        {
            tipl::out() << "saving " << (file_name_stat += ".txt");
            std::string result;
            tract_model->get_quantitative_info(handle,result);
            if(!tipl::write_text_file(file_name_stat,result,tipl::error()))
                return false;
            continue;
        }

        {
            if(cmd.find('.') != std::string::npos)
                cmd = cmd.substr(0,cmd.find('.'));
            else
                file_name_stat += ".txt";
            if(handle->get_name_index(cmd) != handle->slices.size())
            {
                if(!tract_model->save_data_to_file(handle,file_name_stat,cmd))
                    return tipl::error() << "cannot write to " << file_name_stat,false;
                continue;
            }
        }
        tipl::out() << "invalid export option " << cmd;
        return false;
    }
    return true;
}

bool get_tract_profile(tipl::program_option<tipl::out>& po,std::shared_ptr<fib_data> handle,
                       std::filesystem::path file_name,
                       std::shared_ptr<TractModel> tract_model)
{
    tipl::progress prog("get track profile");
    std::string cmd = po.get("profile");
    std::replace(cmd.begin(),cmd.end(),':',' ');
    std::string metrics;
    uint32_t profile_dir = 0;
    float bandwidth = 1.0;

    std::istringstream in(cmd);
    if(!(in >> metrics >> profile_dir >> bandwidth) ||
        profile_dir > 8 || bandwidth <= 0.0f || !std::isfinite(bandwidth))
        return tipl::error() << "invalid --profile specification",false;

    tipl::out() << "metrics: " << metrics << " type: " << profile_dir << " bandwidth: " << bandwidth;

    std::vector<float> values,data_profile,data_ci1,data_ci2;
    // check index
    if(handle->get_name_index(metrics) == handle->slices.size())
        return tipl::error() << "cannot find metrics " << metrics,false;
    tract_model->get_report(handle,profile_dir,bandwidth,metrics,values,data_profile,data_ci1,data_ci2);

    std::replace(cmd.begin(),cmd.end(),' ','.');
    file_name += "." + cmd + ".txt";
    tipl::out() << "save " << file_name;
    std::string result =
        "position\t"+tipl::merge(values,'\t')+
        "\t\nvalue\t"+tipl::merge(data_profile,'\t')+'\t';
    if(!data_ci1.empty())
        result += "\nCI\t"+tipl::merge(data_ci1,'\t')+'\t';
    if(!data_ci2.empty())
        result += "\nCI\t"+tipl::merge(data_ci2,'\t')+'\t';
    return tipl::write_text_file(file_name,result+'\n',tipl::error());
}

bool load_nii(tipl::program_option<tipl::out>& po,
              std::shared_ptr<fib_data> handle,
              const std::filesystem::path& file_name,
              std::vector<std::shared_ptr<ROIRegion> >& regions);
bool get_parcellation(tipl::program_option<tipl::out>& po,ConnectivityMatrix& p,const std::filesystem::path& roi_file_name)
{
    if(!tipl::contains(roi_file_name.u8string(),".")) // specify atlas name (e.g. --connectivity=AAL2)
    {
        if(!p.load_from_atlas(roi_file_name.u8string()))
            return tipl::error() << p.error_msg,false;
    }
    else
    {
        std::vector<std::shared_ptr<ROIRegion> > regions;
        tipl::out() << "open " << roi_file_name;
        if(!load_nii(po,p.handle,roi_file_name,regions)) // specify atlas file (e.g. --connectivity=subject_file.nii.gz)
            return false;
        p.load_from_regions(regions,tipl::remove_all_suffix(std::filesystem::path(roi_file_name).filename().string()));
    }
    if(p.name.empty())
        p.name = (std::filesystem::exists(roi_file_name)) ? roi_file_name.stem().u8string():roi_file_name.u8string();
    return true;
}
bool get_connectivity_matrix(tipl::program_option<tipl::out>& po,
                             std::shared_ptr<fib_data> handle,
                             const std::filesystem::path& output_name,
                             std::shared_ptr<TractModel> tract_model)
{

    for(const auto& each_connectivity : tipl::split(po.get("connectivity"),','))
    for(const auto& each_connectivity_type : tipl::split(po.get("connectivity_type","pass"),','))
    {
        tipl::out() << "generating region-to-region connectome using " << each_connectivity << " by " << each_connectivity_type;

        ConnectivityMatrix data(handle);
        if(!get_parcellation(po,data,each_connectivity))
            return false;
        auto save_file_name = std::filesystem::path(output_name) += ("." + data.name);
        if(!data.calculate(*(tract_model.get()),(each_connectivity_type == "end")))
            return tipl::error() << data.error_msg,false;

        auto connectivity_value = tipl::split(po.get("connectivity_value","all"),',');
        auto connectivity_output = po.get("connectivity_output","matrix");
        bool all = connectivity_value.size() == 1 &&
                   connectivity_value.front() == "all";
        for(size_t m_index = 0;m_index < data.metrics.size();++m_index)
        {
            data.set_metrics(m_index);
            std::string metrics_name = data.metrics[m_index].substr(0,data.metrics[m_index].find('('));
            std::replace(metrics_name.begin(),metrics_name.end(),' ','_');
            if(!all && std::none_of(
                   connectivity_value.begin(),connectivity_value.end(),
                   [&](const auto& value)
                   {
                       return tipl::contains(metrics_name,value);
                   }))
                continue;
            if(tipl::contains(connectivity_output,"connectogram"))
                data.save_connectogram(std::filesystem::path(save_file_name) += ("." + metrics_name + ".connectogram.txt"));
            if(tipl::contains(connectivity_output,"network"))
                data.save_network_property(std::filesystem::path(save_file_name) += ("." + metrics_name + ".network_measures.txt"));
        }
        if(tipl::contains(connectivity_output,"matrix"))
        {
            tipl::out() << "generating r2r and t2r matrices to " << save_file_name << ".connectivity.mat";
            data.save_to_file(std::filesystem::path(save_file_name) += ".connectivity.mat");
        }
    }

    return true;
}

// test example
// --action=trk --source=./test/20100129_F026Y_WANFANGYUN.src.gz.odf8.f3rec.de0.dti.fib.gz --method=0 --fiber_count=5000
extern std::vector<std::filesystem::path> fib_template_list;
std::shared_ptr<fib_data> cmd_load_fib(std::string file_name)
{
    std::shared_ptr<fib_data> handle(new fib_data);
    if (!handle->load_from_file(file_name.length() == 1 && file_name[0]-'0' < fib_template_list.size() ?
                                    fib_template_list[file_name[0]-'0']:std::filesystem::path(file_name)))
        return tipl::error() << handle->error_msg,std::shared_ptr<fib_data>();

    return handle;
}
std::shared_ptr<fib_data> cmd_load_fib(tipl::program_option<tipl::out>& po)
{
    auto handle = cmd_load_fib(po.get_file("source",".fz"));
    if(!handle.get() || !check_other_slices(po,handle))
        return std::shared_ptr<fib_data>();
    if(!tipl::contains(handle->report,"bias field") && po.get("bias_field_correction",1))
        handle->correct_bias_field();
    handle->apply_matched_template();
    return handle;
}


int trk_post(tipl::program_option<tipl::out>& po,
             std::shared_ptr<fib_data> handle,
             std::shared_ptr<TractModel> tract_model,
             std::filesystem::path tract_file_name,bool output_track)
{
    tipl::progress prog("post-tracking analysis");
    if(!tract_model->get_visible_track_count())
        return tipl::out() << "no tract for post-track analysis",0;
    if(po.has("delete_repeat") || po.get("action") == "atk" ||
       po.has("track_id"))
        tract_model->delete_repeated(
            po.get("delete_repeat",float(0.5f)));
    if(po.has("delete_by_length"))
        tract_model->delete_by_length(
            po.get("delete_by_length",float(1)));
    if(!tract_model->get_visible_track_count())
        return tipl::out() << "no tract remains for further actions",0;

    if(po.has("overlap"))
    {
        std::string result;
        auto atlas_name = po.get("overlap");

        tipl::out() << "calculating tract overlap statistics with "
                    << atlas_name << std::endl;

        if(!get_tract_overlap_statistics(
                handle,*tract_model,atlas_name,result))
            return tipl::error() << handle->error_msg,1;

        auto file_name = tract_file_name;
        if(po.has("output") && po.get("output") != "no_file")
        {
            std::filesystem::path output(po.get("output"));
            if(std::filesystem::is_directory(output))
                file_name = output/(tract_file_name.empty() ?
                    tipl::remove_all_suffix(std::filesystem::path(po.get("source")).filename()) :
                    tract_file_name.filename());
            else
                file_name = output;
            if(!tipl::ends_with(file_name.u8string(),{".tt.gz",".trk.gz",".trk",".tck",".trx",".txt",".nii.gz",".nii",".mat"}))
                file_name += "." + po.get("trk_format","tt.gz");
        }
        file_name += "." + atlas_name + ".overlap.txt";

        tipl::out() << "output overlap statistics to "
                    << file_name << std::endl;

        if(!tipl::write_text_file(file_name,result,tipl::error()))
            return 1;
    }

    if(po.has("cluster"))
    {
        std::string cmd = po.get("cluster");
        std::replace(cmd.begin(),cmd.end(),',',' ');
        std::istringstream in(cmd);
        int method = 0,count = 0;
        float detail = 0.0f;
        std::filesystem::path output;
        if(!(in >> method >> count >> detail) ||
            method < 0 || method > 2 || count <= 0 ||
            !std::isfinite(detail) || detail < 0.0f || (!method && detail == 0.0f))
            return tipl::error() << "invalid --cluster specification",1;
        in >> output;
        tipl::out() << "cluster method: " << method << std::endl;
        tipl::out() << "cluster count: " << count << std::endl;
        tipl::out() << "cluster resolution (if method is 0) : " << detail << " mm" << std::endl;
        tipl::out() << "run clustering." << std::endl;
        tract_model->run_clustering(uint8_t(method),uint32_t(count),detail);
        if(output.empty())
            (output = tract_file_name) += "_cluster.txt";
        tipl::out() << "saving " << output << std::endl;
        if(!tipl::write_text_file(
               output,tipl::merge(tract_model->tract_cluster,' '),tipl::error()))
            return 1;
    }
    if(po.has("recognize"))
    {
        std::vector<unsigned int> labels;
        std::vector<std::string> names;
        if(!handle->recognize(tract_model,labels,names))
            return tipl::error() << handle->error_msg,1;
        auto output = po.get("recognize");
        if(!tipl::write_text_file(
               output+".label.txt",tipl::merge(labels,' '),tipl::error()) ||
           !tipl::write_text_file(
               output+".name.txt",names,tipl::error()))
            return 1;
        tract_model->tract_cluster = std::move(labels);
    }

    if (po.has("output"))
    {
        std::string output = po.get("output");
        if(output == "no_file")
            output_track = false;
        else
        {
            std::filesystem::path out(output);
            if(std::filesystem::is_directory(out))
                tract_file_name = out/(tract_file_name.empty() ?
                                             tipl::remove_all_suffix(std::filesystem::path(po.get("source")).filename()) :
                                             tract_file_name.filename());
            else
                tract_file_name = out;

            output_track = true;
        }
    }

    if(output_track)
    {
        if(!tipl::ends_with(tract_file_name.u8string(),{".tt.gz",".trk.gz",".trk",".tck",".trx",".txt",".nii.gz",".nii",".mat"}))
            tract_file_name += "." + po.get("trk_format","tt.gz");
        bool failed = false;
        if(po.has("ref")) // save track in T1W/T2W space
        {
            auto new_slice = std::make_shared<CustomSliceModel>(handle,po.get("ref"));
            if(!new_slice->load_slices())
                return tipl::error() << new_slice->error_msg,1;
            new_slice->wait();
            if(!tract_model->save_transformed_tract(tract_file_name,new_slice->dim,new_slice->vs,new_slice->trans_to_mni,new_slice->to_slice,false))
                failed = true;
        }
        else
        if (!tract_model->save_tracts_to_file(tract_file_name))
            failed = true;

        if(failed)
            return tipl::error() << "cannot save tracks as " << tract_file_name << ". Please check write permission, directory, and disk space.",1;
    }

    auto addPrefixToFilename = [](std::filesystem::path p,std::string prefix) -> std::string
    {
        p.replace_filename(prefix + p.filename().string());
        return p.string();
    };

    if(po.has(("template_track")) &&
       !tract_model->save_tracts_in_template_space(handle,
        po.get("template_track").empty() ? addPrefixToFilename(tract_file_name,"T_") :po.get("template_track")))
        return tipl::error() << "failed to save --template_track",1;
    if(po.has(("mni_track")) &&
       !tract_model->save_tracts_in_template_space(handle,
        po.get("mni_track").empty() ? addPrefixToFilename(tract_file_name,"mni_") : po.get("mni_track"),true))
        return tipl::error() << "failed to save --mni_track",1;
    if(po.has(("end_point")) &&
        !tract_model->save_end_points(po.get("end_point").empty() ?
            std::filesystem::path(tract_file_name) += ".end.txt" : std::filesystem::path(po.get("end_point"))))
        return tipl::error() << "failed to save --end_point",1;

    if(po.has(("end_point1")) || po.has(("end_point2")))
    {
        std::vector<tipl::vector<3,short> > points1,points2;
        tract_model->to_end_point_voxels(points1,points2);
        ROIRegion end1(handle),end2(handle);
        end1.add_points(std::move(points1));
        end2.add_points(std::move(points2));
        if(po.has(("end_point1")) &&
            !end1.save_region_to_file(po.get("end_point1").empty() ?
                std::filesystem::path(tract_file_name) += ".end1.txt" : std::filesystem::path(po.get("end_point1"))))
            return tipl::error() << "failed to save --end_point1",1;
        if(po.has(("end_point2")) &&
            !end2.save_region_to_file(po.get("end_point2").empty() ?
                std::filesystem::path(tract_file_name) += ".end2.txt" : std::filesystem::path(po.get("end_point2"))))
            return tipl::error() << "failed to save --end_point2",1;
    }
    if(prog.aborted()) return 1;
    if(po.has("connectivity") || po.has("export"))
        for(size_t i = 0;prog(i,handle->slices.size());++i)
            if(!handle->slices[i]->optional())
                handle->slices[i]->get_image();

    return prog.aborted() ||
           (po.has("connectivity") &&
            !get_connectivity_matrix(po,handle,tract_file_name,tract_model)) ||
           (po.has("export") &&
            !get_tract_info(po,handle,tract_file_name,tract_model)) ||
           (po.has("profile") &&
            !get_tract_profile(po,handle,tract_file_name,tract_model));
}
bool load_region(tipl::program_option<tipl::out>& po,std::shared_ptr<fib_data> handle,
                 ROIRegion& roi,const std::string& region_text);
bool load_roi(tipl::program_option<tipl::out>& po,std::shared_ptr<fib_data> handle,std::shared_ptr<RoiMgr> roi_mgr)
{
    const int total_count = 20;
    static const char roi_names[total_count][5] = {"roi","roi2","roi3","roi4","roi5","roa","roa2","roa3","roa4","roa5","end","end2","seed","ter","ter2","ter3","ter4","ter5","nend","lim"};
    static const unsigned char type[total_count] = {0,0,0,0,0,1,1,1,1,1,2,2,3,4,4,4,4,4,5,6};

    for(int index = 0;index < total_count;++index)
    if (po.has(roi_names[index]))
    {
        ROIRegion roi(handle);
        for(const auto& each : tipl::split(po.get(roi_names[index]),','))
        {
            if(roi.perform(each) && (tipl::out() << "apply region operation: " << each,true))
                continue;
            ROIRegion other_roi(handle);
            if(!load_region(po,handle,roi.region.empty() ? roi : other_roi,each))
                return false;
            if(!other_roi.region.empty())
                roi.add_points(roi.is_same_space(other_roi) ?
                                   std::move(other_roi.region) :
                                   other_roi.to_space(roi.dim,roi.to_diffusion_space));
        }
        roi_mgr->setRegions(roi.region,roi.dim,roi.to_diffusion_space,type[index],po.get(roi_names[index]).c_str());
    }
    if(po.has("track_id"))
    {
        tipl::out() << "Consider using action atk for automatic fiber tracking" << std::endl;
        if(!handle->load_track_atlas(true/*symmetric*/))
            return tipl::error() << handle->error_msg,false;
        std::string name = po.get("track_id");
        if(name.empty())
            return tipl::error() << "empty track_id",false;
        if(name[0] >= '0' && name[0] <= '9')
        {
            size_t track_id = std::stoi(name);
            if(track_id >= handle->tractography_name_list.size())
                return tipl::error() << "invalid track_id",false;
            name = handle->tractography_name_list[track_id];
        }
        roi_mgr->set_auto_track(name,po.get("tolerance",handle->default_tolerance()),po.get("use_roi",1));
    }
    return true;
}

int trk(tipl::program_option<tipl::out>& po,std::shared_ptr<fib_data> handle);
int trk(tipl::program_option<tipl::out>& po)
{
    try{
        std::shared_ptr<fib_data> handle = cmd_load_fib(po);
        if(!handle.get())
            return 1;
        return trk(po,handle);
    }
    catch(std::exception const&  ex)
    {
        tipl::error() << "program terminated due to exception: " << ex.what() << std::endl;
    }
    catch(...)
    {
        tipl::error() << "program terminated due to unknown exception" << std::endl;
    }
    return 1;
}

void setup_trk_param(std::shared_ptr<fib_data> handle,ThreadData& tracking_thread,tipl::program_option<tipl::out>& po)
{
    tipl::progress prog("tracking parameters:");
    tracking_thread.param.default_otsu = po.get("otsu_threshold",tracking_thread.param.default_otsu);
    tracking_thread.param.threshold = po.get("fa_threshold",tracking_thread.param.threshold);
    tracking_thread.param.dt_threshold = po.get("dt_threshold",po.has("dt_metric1") ? 0.2f : tracking_thread.param.dt_threshold);
    tracking_thread.param.cull_cos_angle = float(std::cos(po.get("turning_angle",0.0)*3.14159265358979323846/180.0));
    tracking_thread.param.step_size = po.get("step_size",tracking_thread.param.step_size);
    tracking_thread.param.smooth_fraction = po.get("smoothing",tracking_thread.param.smooth_fraction);
    tracking_thread.param.min_length = po.get("min_length",handle->default_min_length());
    tracking_thread.param.max_length = std::max<float>(tracking_thread.param.min_length,po.get("max_length",handle->default_max_length()));

    tracking_thread.param.track_voxel_ratio = po.get("track_voxel_ratio",handle->default_track_voxel_ratio());
    tracking_thread.param.random_seed = uint8_t(po.get("random_seed",int(tracking_thread.param.random_seed)));
    tracking_thread.param.tracking_method = uint8_t(po.get("method",int(tracking_thread.param.tracking_method)));
    tracking_thread.param.check_ending = uint8_t(po.get("check_ending",po.has("track_id") ? 1 : 0)) && !(po.has("dt_metric1"));
    tracking_thread.param.tip_iteration = uint8_t(po.get("tip_iteration", (po.has("track_id") || po.has("dt_metric1") ) ? 16 : 0));

    if(po.has("dt_metric1") || po.has("seed_count"))
        tracking_thread.param.max_tract_count = tracking_thread.param.max_seed_count = po.get("seed_count",tracking_thread.param.max_seed_count);
    else
        if(po.has("tract_count"))
            tracking_thread.param.max_tract_count = po.get("tract_count",0);


    if(po.has("parameter_id"))
        tracking_thread.param.set_code(po.get("parameter_id"));

}
extern std::vector<std::string> template_name_list;
void set_template(std::shared_ptr<fib_data> handle,tipl::program_option<tipl::out>& po)
{
    handle->apply_matched_template();
    if(po.has("template") || handle->tractography_atlas_file_name.empty())
        handle->set_template_id(
            po.get("template",template_name_list,size_t(0)));
    if(po.has("tractography_atlas"))
        handle->set_tractography_atlas(po.get("tractography_atlas"));
    if(po.has("search_count"))
        handle->search_count = po.get("search_count",handle->search_count);
}
int trk(tipl::program_option<tipl::out>& po,std::shared_ptr<fib_data> handle)
{
    if(po.has("threshold_index"))
    {
        if(!handle->dir.set_tracking_index(po.get("threshold_index")))
            return tipl::error() << "cannot find the index",1;
    }
    bool differential = po.has("dt_metric1");
    if(differential != po.has("dt_metric2"))
        return tipl::error() << "both --dt_metric1 and --dt_metric2 are required",1;
    if(differential)
    {
        tipl::out() << "enable differential tracking. available metrics: "
                    << tipl::merge(handle->get_index_list(),' ');
        if(!handle->set_dt_index(
               {po.get("dt_metric1"),po.get("dt_metric2")},
               po.get("dt_threshold_type",0)))
            return tipl::error() << handle->error_msg,1;
    }

    set_template(handle,po);

    ThreadData tracking_thread(handle);
    setup_trk_param(handle,tracking_thread,po);

    {
        tipl::progress prog("setting up regions");
        if(!load_roi(po,handle,tracking_thread.roi_mgr))
            return 1;
    }

    std::shared_ptr<TractModel> tract_model(new TractModel(handle));
    {
        tipl::progress prog("fiber tracking");
        tracking_thread.run(tipl::max_thread_count,true);
        tract_model->report += tracking_thread.report.str();
        if(po.has("report") &&
           !tipl::write_text_file(
               po.get("report"),tract_model->report,tipl::error()))
            return 1;

        tracking_thread.fetchTracks(tract_model.get());
    }

    tract_model->trim(tracking_thread.param.tip_iteration);

    tipl::out() << tract_model->get_visible_track_count() << " tracts are generated using " << tracking_thread.get_total_seed_count() << " seeds."<< std::endl;

    return trk_post(po,handle,tract_model,po.get("source")+".tt.gz",true);
}
