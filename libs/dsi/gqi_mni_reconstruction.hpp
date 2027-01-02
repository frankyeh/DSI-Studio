#ifndef MNI_RECONSTRUCTION_HPP
#define MNI_RECONSTRUCTION_HPP
#include <QFileInfo>
#include <chrono>
#include "basic_voxel.hpp"
#include "basic_process.hpp"
#include "gqi_process.hpp"

extern std::vector<std::filesystem::path> qa_template_list,iso_template_list,t1w_template_list;
class DWINormalization  : public BaseProcess
{
protected:
    tipl::shape<3> native_geo;
    tipl::vector<3> native_vs;
protected:
    tipl::image<3,tipl::vector<3> > mapping;
protected:
    tipl::matrix<3,3,float> affine_phys;
    tipl::vector<3> half_inv_vs;
protected:
    std::vector<float> jdet;
protected:
    typedef tipl::const_pointer_image<3,float> point_image_type;
    std::vector<point_image_type> ptr_images;

public:
    virtual void init(Voxel& voxel)
    {
        tipl::progress prog("QA/ISO normalization");
        tipl::reg::mm_reg<tipl::out> reg;
        reg.skip_reverse = true;
        reg.param = voxel.reg_param;
        reg.modality_names = {"qa","iso"};
        reg.export_intermediate = voxel.needs("debug");

        if(!reg.load_template<tipl::io::gz_nifti>(0,qa_template_list[voxel.template_id]) ||
           !reg.load_template<tipl::io::gz_nifti>(1,iso_template_list[voxel.template_id]))
            throw std::runtime_error("cannot load anisotropy/isotropy template");

        reg.I[0] = tipl::reg::subject_image_pre(std::move(voxel.qa_map));
        reg.I[1] = tipl::reg::subject_image_pre(std::move(voxel.iso_map));
        reg.Is = native_geo = voxel.dim;
        reg.Ivs = native_vs = voxel.vs;
        tipl::io::initial_nifti_srow(reg.IR,native_geo,native_vs);

        if(!voxel.other_modality_template.empty())
        {
            tipl::out() << "adding " << voxel.other_modality_template << " as template for registration";
            if(!reg.load_template<tipl::io::gz_nifti>(2,voxel.other_modality_template))
                throw std::runtime_error(std::string("cannot load template: ") + voxel.other_modality_template);
            for(unsigned int i = 0;i < 3;++i)
                if(!(voxel.other_modality_vs[i] > 0.0f && std::isfinite(voxel.other_modality_vs[i])))
                    throw std::runtime_error("invalid voxel size in registration modality");
            reg.modality_names[2] = "other";
            tipl::out() << "moving QA/ISO to the registration modality space";
            reg.I[2] = tipl::reg::subject_image_pre(tipl::image<3>(voxel.other_modality_subject));
            reg.Is = voxel.other_modality_subject.shape();
            reg.Ivs = voxel.other_modality_vs;
            tipl::io::initial_nifti_srow(reg.IR,reg.Is,reg.Ivs);
            for(size_t i = 0;i < 2;++i)
                reg.I[i] = tipl::resample(reg.I[i],reg.Is,voxel.other_modality_trans);
        }

        const auto reg_geo = reg.Is; // full-resolution registration space: DWI, or the added modality
        const auto reg_trans = reg.IR;
        const auto reg_ttrans = reg.ItR;
        const auto manual_T = voxel.manual_alignment ?
            tipl::transformation_matrix<float,3>(voxel.qsdr_arg,reg.Its,reg.Itvs,reg.Is,reg.Ivs) :
            tipl::transformation_matrix<float,3>();
        reg.match_resolution(false);


        {
            tipl::progress prog("registration");
            if(!prog.run(3,[&](auto& p)
            {
                if(voxel.manual_alignment)
                {
                    // map uncropped full-res manual alignment into the post-match_resolution grid
                    reg.arg = tipl::transformation_matrix<float,3>(tipl::from_space(reg.ItR).to(reg_ttrans))
                        .accumulate(manual_T)
                        .accumulate(tipl::transformation_matrix<float,3>(tipl::from_space(reg_trans).to(reg.IR)))
                        .to_affine_param(reg.Its,reg.Itvs,reg.Is,reg.Ivs);
                    tipl::out() << "manual alignment:" << reg.arg;
                    reg.calculate_linear_r();
                }
                else
                    reg.linear_reg(tipl::prog_aborted);
                ++p;
                if((voxel.R2 = tipl::max_value(reg.r)) < 0.4f)
                    tipl::warning() << "poor registration found in linear registration. Please check image quality or orientation. consider using manual alignment.";

                if(!reg.nonlinear_reg(tipl::prog_aborted))
                    return false;
                ++p;
                return true;
            }))
                throw std::runtime_error(reg.error_msg.empty() ? "reconstruction canceled" : reg.error_msg);

            voxel.R2 = reg.r[1]*reg.r[1];
            tipl::out() << "nonlinear R2: " << voxel.R2 << std::endl;
            if(voxel.R2 < 0.3f)
                tipl::warning() << "poor registration found in nonlinear registration. Please check image quality or image orientation";

            auto new_ItR = reg.ItR;
            auto new_Its = reg.Its;
            new_ItR[0] = new_ItR[5] = -voxel.qsdr_reso;
            new_ItR[10] = voxel.qsdr_reso;
            if(reg.Itvs[0] != voxel.qsdr_reso)
                new_Its = tipl::shape<3>(uint32_t(float(reg.Its.width())*reg.Itvs[0]/voxel.qsdr_reso),
                                         uint32_t(float(reg.Its.height())*reg.Itvs[1]/voxel.qsdr_reso),
                                         uint32_t(float(reg.Its.depth())*reg.Itvs[2]/voxel.qsdr_reso));

            // if subject data is only a fragment of FOV, crop images
            if(voxel.partial_min != voxel.partial_max)
            {
                tipl::out() << "partial reconstruction" << std::endl;
                tipl::vector<3> shift(reg.ItR[3],reg.ItR[7],reg.ItR[11]);
                auto bmin = voxel.partial_min - shift;
                auto bmax = voxel.partial_max - shift;
                tipl::out() << "partial min/max: " << voxel.partial_min << " " << voxel.partial_max;
                tipl::out() << "voxel min/max: " << bmin << " " << bmax;
                for(int i = 0;i < 3;++i)
                {
                    if(bmin[i] > bmax[i])
                        std::swap(bmin[i],bmax[i]);
                    if(bmin[i] < 0.0f || bmax[i] > reg.Its[i]*reg.Itvs[i])
                        throw std::runtime_error("out of bounding box in partial reconstruction.");
                }

                // update transformation and dimension
                new_ItR[3] -= bmin[0];
                new_ItR[7] -= bmin[1];
                new_ItR[11] += bmin[2];
                bmax -= bmin;
                bmax /= voxel.qsdr_reso;
                new_Its = tipl::shape<3>(bmax.begin());
            }

            reg.to_I_space(reg_geo,reg_trans);
            reg.to_It_space(new_Its,new_ItR);
            auto affine = reg.T();
            mapping.swap(reg.to2from);
            if(!voxel.other_modality_template.empty()) // registration space to DWI voxels
            {
                affine.accumulate(voxel.other_modality_trans);
                tipl::par_for(mapping.size(),[&](size_t i){voxel.other_modality_trans(mapping[i]);});
            }
            // Physical Jacobian fallback for edge voxels: native mm per template mm (matches mapping)
            for(unsigned int i = 0;i < 3;++i)
                if(!(native_vs[i] > 0.0f && std::isfinite(native_vs[i]) && reg.Itvs[i] > 0.0f && std::isfinite(reg.Itvs[i])))
                    throw std::runtime_error("invalid voxel size for QSDR Jacobian");
            for(unsigned int j = 0;j < 3;++j)
                half_inv_vs[j] = 0.5f/reg.Itvs[j];
            for(unsigned int i = 0;i < 3;++i)
                for(unsigned int j = 0;j < 3;++j)
                    affine_phys[i*3+j] = affine[i*3+j]*native_vs[i]/reg.Itvs[j];

        }

        // assign mask
        voxel.mask = reg.It[0] > 0.0f;


        // setup voxel data for QSDR
        {
            voxel.qsdr = true;
            voxel.dim = reg.Its;
            voxel.vs = reg.Itvs;
            voxel.trans_to_mni = reg.ItR;
            tipl::out() << "output resolution: " << reg.Itvs[0] << std::endl;
            tipl::out() << "output dimension: " << reg.Its << std::endl;

            // other image
            if(!voxel.other_image.empty())
            {
                for(unsigned int i = 0;i < voxel.other_image.size();++i)
                {
                    auto& I = voxel.other_image[i];
                    if(I.empty())
                        continue;
                    tipl::image<3> new_other_image(voxel.dim);
                    bool need_transform = (I.shape() != native_geo || voxel.other_image_voxel_size[i] != native_vs);
                    const auto& trans = voxel.other_image_trans[i];
                    tipl::par_for(voxel.dim.size(),[&](size_t index)
                    {
                        new_other_image[index] = I[need_transform ? trans((const tipl::vector<3>&)mapping[index]) : mapping[index]];
                    });
                    tipl::lower_threshold(new_other_image,0);
                    I.swap(new_other_image);
                    voxel.other_image_voxel_size[i] = voxel.vs;
                    voxel.other_image_trans[i].identity();
                }
            }
            //if(voxel.needs("vol"))
            jdet.resize(voxel.dim.size());
            // setup raw DWI
            ptr_images.clear();
            for (unsigned int index = 0; index < voxel.dwi_data.size(); ++index)
                ptr_images.push_back(tipl::make_image(voxel.dwi_data[index],native_geo));
        }
    }

    tipl::vector<3,int> mni_to_voxel_index(Voxel& voxel,int x,int y,int z) const
    {
        x = int(voxel.trans_to_mni[3])-x;
        y = int(voxel.trans_to_mni[7])-y;
        z -= int(voxel.trans_to_mni[11]);
        x /= voxel.vs[0];
        y /= voxel.vs[1];
        z /= voxel.vs[2];
        return tipl::vector<3,int>(x,y,z);
    }
    virtual void run(Voxel& voxel, VoxelData& data)
    {
        // calculate physical Jacobian (native mm per template mm) directly from the sampling map
        {
            tipl::pixel_index<3> pos_index(data.voxel_index,voxel.dim);
            if(!mapping.shape().is_edge(pos_index))
            {
                const size_t w = mapping.width(),wh = mapping.plane_size();
                const size_t idx = pos_index.index();
                const auto vx = (mapping[idx+1]-mapping[idx-1])*half_inv_vs[0];
                const auto vy = (mapping[idx+w]-mapping[idx-w])*half_inv_vs[1];
                const auto vz = (mapping[idx+wh]-mapping[idx-wh])*half_inv_vs[2];
                data.jacobian[0] = vx[0]*native_vs[0]; data.jacobian[1] = vy[0]*native_vs[0]; data.jacobian[2] = vz[0]*native_vs[0];
                data.jacobian[3] = vx[1]*native_vs[1]; data.jacobian[4] = vy[1]*native_vs[1]; data.jacobian[5] = vz[1]*native_vs[1];
                data.jacobian[6] = vx[2]*native_vs[2]; data.jacobian[7] = vy[2]*native_vs[2]; data.jacobian[8] = vz[2]*native_vs[2];
            }
            else
                data.jacobian = affine_phys;
        }

        data.space.resize(ptr_images.size()); // before the out-of-fov return, so the zeros cover every dwi even at a thread's first voxel
        tipl::interpolator::cubic<3> interpolation;
        if(!interpolation.get_location(native_geo,mapping[data.voxel_index]))
        {
            std::fill(data.space.begin(),data.space.end(),0);
            std::fill(data.jacobian.begin(),data.jacobian.end(),0.0);
            return;
        }
        for (unsigned int i = 0; i < ptr_images.size(); ++i)
            interpolation.estimate(ptr_images[i],data.space[i]);

        tipl::lower_threshold(data.space.begin(),data.space.end(),0.0f);

        if(!jdet.empty())
            jdet[data.voxel_index] = std::abs(data.jacobian.det());
    }
    virtual void end(Voxel& voxel,tipl::io::gz_mat_write& mat_writer)
    {
        voxel.qsdr = false;
        double sum = 0.0;
        size_t sum_count = 0;
        for(size_t i = 0;i < jdet.size();++i)
            if(jdet[i] != 0.0f)
            {
                sum += jdet[i];
                ++sum_count;
            }
        if(sum != 0.0)
            tipl::multiply_constant(jdet,double(sum_count)/sum);
        for(size_t i = 0;i < jdet.size();++i)
            if(jdet[i] == 0.0f)
                jdet[i] = 1.0f;

        mat_writer.write<tipl::io::masked_sloped>("vol",jdet,voxel.dim.plane_size());
        mat_writer.write("native_dimension",native_geo);
        mat_writer.write("native_voxel_size",native_vs);
    }

};

#endif//MNI_RECONSTRUCTION_HPP
