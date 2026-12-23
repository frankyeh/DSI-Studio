#include <QBuffer>
#include <QImageReader>
#include <QFile>
#include <QTextStream>
#include "img.hpp"
std::map<std::string,std::string> dicom_dictionary;
extern std::vector<std::vector<std::string> > unet_http;
bool download_unet_model(tipl::ml3d::tissue_seg& unet,const std::string& name);
bool estimate_bias_field(const tipl::image<3>& I,tipl::image<3>& log_bias_field,const tipl::vector<3>& vs);
bool variant_image::command(std::string cmd,std::string param1)
{
    bool result = true;
    error_msg.clear();
    if(cmd == "change_type")
        change_type(decltype(pixel_type)(std::stoi(param1)));
    else
    apply([&](auto& I)
    {
        if(cmd == "bias_field_correction")
        {
            if(dim4 > 1)
                return error_msg = "bias field correction does not support 4D images",result = false,void();
            tipl::image<3> bias_field;
            if(!estimate_bias_field(tipl::image<3>(I),bias_field,vs))
                return error_msg = "failed to estimate bias field",result = false,void();
            using pixel_t = typename std::decay_t<decltype(I)>::value_type;
            tipl::par_for(I.size(),[&](size_t idx)
            {
                double v = double(I[idx])*std::exp(-double(bias_field[idx]));
                if constexpr(std::is_floating_point_v<pixel_t>)
                    I[idx] = pixel_t(v);
                else
                    I[idx] = pixel_t(std::clamp(std::round(v),0.0,double(std::numeric_limits<pixel_t>::max())));
            });
            return;
        }

        if(cmd == "brain_bias_correction")
        {
            if(dim4 > 1)
                return error_msg = "brain bias correction does not support 4D images",result = false,void();

            // parse model name and optional scalp scale (default 0.5)
            std::string model_name = param1,scale_str;
            if(auto sep = param1.find('\n');sep != std::string::npos)
            {
                model_name = param1.substr(0,sep);
                scale_str = param1.substr(sep+1);
            }
            else if(auto csep = param1.find(',');csep != std::string::npos)
            {
                model_name = param1.substr(0,csep);
                scale_str = param1.substr(csep+1);
            }
            if(model_name.empty())
                return error_msg = "missing model for brain_bias_correction",result = false,void();
            double scalp_scale = 0.5;
            if(!scale_str.empty())
            {
                size_t parsed_len = 0;
                try
                {
                    scalp_scale = std::stod(scale_str,&parsed_len);
                }
                catch(...)
                {
                    return error_msg = "invalid scalp scale: " + scale_str,result = false,void();
                }
                if(parsed_len != scale_str.size() || !std::isfinite(scalp_scale) || scalp_scale < 0.0)
                    return error_msg = "invalid scalp scale: " + scale_str,result = false,void();
            }

            // sanitize input to finite non-negative float (handles negative values / negative scl_inter)
            const size_t n_vox = I.size();
            tipl::image<3> I_pos(I.shape());
            tipl::par_for(n_vox,[&](size_t idx)
            {
                float v = float(I[idx]);
                I_pos[idx] = (std::isfinite(v) && v > 0.0f) ? v : 0.0f;
            });

            // 1) UNet soft brain mask in native orientation (permute local vs with axes)
            auto J = I_pos;
            auto unet_vs = vs;
            auto T_lps = T;
            tipl::ml3d::tissue_seg unet;
            auto flip_swap_seq = tipl::io::toLPS(tipl::vector<3,int>(J.shape()).begin(),unet_vs.begin(),T_lps.begin());
            tipl::io::apply_flip_swap_seq(J,flip_swap_seq);
            const bool model_ok = std::filesystem::is_regular_file(model_name) ?
                unet.load_model<tipl::io::gz_mat_read>(model_name) :
                download_unet_model(unet,std::filesystem::path(model_name).stem().string());
            if(!model_ok || !unet.forward(std::move(J),unet_vs))
                return error_msg = unet.error_msg,result = false,void();
            tipl::io::apply_flip_swap_seq(unet.data.fg_prob,flip_swap_seq,true);
            auto& fg_prob = unet.data.fg_prob;
            if(fg_prob.shape() != I_pos.shape())
                return error_msg = "brain mask shape mismatch",result = false,void();
            tipl::upper_lower_threshold(fg_prob,0.0f,1.0f);

            // 2) brain-only bias field estimation (hard mask avoids log-attenuation bias at soft boundary)
            tipl::image<3> brain(I_pos.shape());
            tipl::par_for(n_vox,[&](size_t idx)
            {
                brain[idx] = fg_prob[idx] > 0.5f ? I_pos[idx] : 0.0f;
            });
            tipl::image<3> bias_field;
            if(!estimate_bias_field(brain,bias_field,vs))
                return error_msg = "failed to estimate bias field",result = false,void();
            tipl::par_for(n_vox,[&](size_t idx)
            {
                brain[idx] = float(double(I_pos[idx])*double(fg_prob[idx])*std::exp(-double(bias_field[idx])));
            });

            // 3) 99.5th-percentile reference for brain and optional scalp residual
            auto percentile_995 = [](std::vector<float>& vals) -> double
            {
                if(vals.empty())
                    return 0.0;
                auto pos = vals.begin()+std::min<size_t>(size_t(double(vals.size())*0.995),vals.size()-1);
                std::nth_element(vals.begin(),pos,vals.end());
                return double(*pos);
            };
            std::vector<float> brain_vals,scalp_vals;
            brain_vals.reserve(n_vox/4);
            if(scalp_scale > 0.0)
                scalp_vals.reserve(n_vox/4);
            for(size_t idx = 0;idx < n_vox;++idx)
            {
                const float p = fg_prob[idx];
                if(p > 0.5f)
                {
                    if(brain[idx] > 0.0f)
                        brain_vals.push_back(brain[idx]);
                }
                else if(scalp_scale > 0.0)
                {
                    const float s = I_pos[idx]*(1.0f-p);
                    if(s > 0.0f)
                        scalp_vals.push_back(s);
                }
            }
            const double b_p995 = percentile_995(brain_vals);
            if(b_p995 <= 0.0)
                return error_msg = "empty brain mask",result = false,void();
            const double b_gain = 255.0/b_p995;

            const double s_p995 = scalp_scale > 0.0 ? percentile_995(scalp_vals) : 0.0;
            const double s_ref = s_p995 > 0.0 ? std::max(s_p995,scalp_scale*b_p995) : 0.0;
            const double s_gain = s_ref > 0.0 ? scalp_scale*255.0/s_ref : 0.0;

            // 4) combine normalized brain + scaled scalp into uint8
            tipl::image<3,unsigned char,tipl::buffer_container> out(I_pos.shape());
            tipl::par_for(n_vox,[&](size_t idx)
            {
                double v = std::min(double(brain[idx]),b_p995)*b_gain;
                if(s_gain > 0.0)
                {
                    const double s = double(I_pos[idx])*(1.0-double(fg_prob[idx]));
                    v += std::min(s,s_ref)*s_gain;
                }
                out[idx] = static_cast<unsigned char>(std::clamp(std::round(v),0.0,255.0));
            });

            I.clear();
            I_int8 = std::move(out);
            return;
        }


        if(cmd == "brain_extraction" || cmd == "segmentation" || cmd == "deface")
        {
            auto J = I;
            tipl::ml3d::tissue_seg unet;
            auto flip_swap_seq = tipl::io::get_flip_swap_seq(T);
            tipl::io::apply_flip_swap_seq(unet.data.mask,flip_swap_seq);
            tipl::io::apply_flip_swap_seq(J,flip_swap_seq);
            if(!download_unet_model(unet,std::filesystem::path(param1).stem().string()) ||
               !unet.forward(std::move(J),vs))
                return tipl::error() << unet.error_msg,result = false,void();


            if(cmd == "brain_extraction")
            {
                tipl::io::apply_flip_swap_seq(unet.data.fg_prob,flip_swap_seq,true);
                I *= unet.data.fg_prob;
            }
            if(cmd == "deface")
            {
                using namespace tipl;
                using namespace tipl::morphology;
                tipl::io::apply_flip_swap_seq(unet.data.mask,flip_swap_seq,true);

                auto mask = I > 0;
                closing(downsampling(dndnco(mask))) *=
                    dilation_by_radius(smoothing(closing(downsampling(unet.data.mask))),12/vs[0]);
                // expand the mask to include tissue nearby the brain tissue

                I *= tipl::filter::gaussian(
                        unet.data.fg_prob = upsample_with_padding(mask,unet.data.fg_prob.shape()),2);

            }
            if(cmd == "segmentation")
            {
                I.clear();
                tipl::io::apply_flip_swap_seq(unet.data.label,flip_swap_seq,true);
                I_int8 = std::move(unet.data.label);
            }

            return;
        }

        if(cmd == "rotate_to_image" || cmd == "warp_to_image" || cmd == "brain_reg" || cmd == "apply_to_image")
        {
            const bool brain_reg = cmd == "brain_reg";
            const auto parts = brain_reg ? tipl::split(param1,'\n') : std::vector<std::string>{param1};
            tipl::io::gz_nifti nii(parts[0],std::ios::in);
            if(!nii)
                return error_msg = nii.error_msg,result = false,void();

            tipl::image<3,unsigned char> seg_nat;
            if(cmd == "apply_to_image")
            {
                if(r.r.front() == 0.0f)
                    return error_msg = "run registration first to get the mapping field",result = false,void();
                I.resize(r.Is);
                if(!(is_label ? nii.to_space<tipl::interpolation::majority>(I,r.IR):
                          nii.to_space<tipl::interpolation::linear>(I,r.IR)))
                    return error_msg = "failed to read file data",result = false,void();
            }
            else
            {
                r.clear();
                r.Ivs = vs; r.IR = T; r.Is_is_mni = is_mni;

                nii.get_image_transformation(T); // target native T before toLPS

                tipl::image<3> It;
                if(!(nii >> It >> r.Itvs >> r.ItR >> r.Its >> r.It_is_mni >> [&](const std::string& e){error_msg = e;}))
                    return result = false,void();

                tipl::io::apply_flip_swap_seq(I,tipl::io::toLPS(tipl::vector<3,int>(I.shape()).begin(),r.Ivs.begin(),r.IR.begin()));
                r.Is = I.shape();
                r.It[0] = tipl::reg::template_image_pre(std::move(It));

                bool terminated = false;
                if(brain_reg)
                {
                    if(parts.size() < 2 || parts[1].empty())
                        return error_msg = "missing model for brain_reg",result = false,void();
                    tipl::ml3d::tissue_seg unet;
                    if(!download_unet_model(unet,std::filesystem::path(parts[1]).stem().string()))
                        return error_msg = unet.error_msg,result = false,void();

                    tipl::image<3> I_fh(I);
                    auto mask_brain = [&](const tipl::image<3,unsigned char>& label)
                    {
                        tipl::image<3> brain(I_fh);
                        tipl::preserve(brain,label);
                        return tipl::reg::subject_image_pre(std::move(brain));
                    };

                    // 1) rough U-Net brain extraction on fullhead LPS image
                    if(!unet.forward(I_fh,r.Ivs))
                        return error_msg = unet.error_msg,result = false,void();
                    if(!tipl::max_value(unet.data.label))
                        return error_msg = "empty first U-Net brain mask",result = false,void();
                    r.I[0] = mask_brain(unet.data.label);

                    // 2) brain-only 12-DOF MI affine registration (keep r.It[0] unmasked for step 4)
                    r.match_fov = false;
                    r.linear_param = {tipl::reg::affine,tipl::reg::mutual_info,tipl::reg::large_bound};
                    r.linear_reg(terminated);
                    r.match_fov = true;
                    if(terminated)
                        return error_msg = "aborted",result = false,void();

                    // 3) refined U-Net in standard template scale, pulled back to native space
                    unet.data.mask.clear();
                    unet.data.fg_prob.clear();
                    unet.data.model_dim = unet.dim;
                    unet.data.model_vs = unet.vs;
                    if(!unet.forward(tipl::resample(I_fh,r.Its,r.T()),r.Itvs))
                        return error_msg = unet.error_msg,result = false,void();
                    seg_nat = tipl::resample<tipl::interpolation::nearest>(unet.data.label,r.Is,r.invT());
                    if(!tipl::max_value(seg_nat))
                        return error_msg = "empty refined U-Net brain mask",result = false,void();
                    r.I[0] = mask_brain(seg_nat);

                    // 4) rigid part of the affine fit, brain centroids aligned, refine 6-DOF MI locally
                    auto centroid_offset = [](const auto& img,const tipl::vector<3>& img_vs)
                    {
                        auto cm = tipl::center_of_mass_binary(img);
                        tipl::vector<3> p;
                        for(int d = 0;d < 3;++d)
                            p[d] = (cm[d]-0.5f*float(img.shape()[d]))*img_vs[d];
                        return p;
                    };
                    r.arg.to_rigid();
                    float R[9];
                    tipl::rotation_matrix(r.arg.rotation,R,tipl::vdim<3>());
                    const auto pf = centroid_offset(r.It[0],r.Itvs),pt = centroid_offset(seg_nat,r.Ivs);
                    for(int c = 0;c < 3;++c)
                        r.arg.translocation[c] = R[c]*pt[0]+R[3+c]*pt[1]+R[6+c]*pt[2]-pf[c];

                    r.linear_param = {tipl::reg::rigid_body,tipl::reg::mutual_info,tipl::reg::narrow_bound};
                    r.linear_reg(terminated);
                }
                else
                {
                    const bool warp = cmd[0] == 'w';
                    r.I[0] = tipl::reg::subject_image_pre(tipl::image<3>(I));
                    r.linear_param.reg_type = warp ? tipl::reg::affine : tipl::reg::rigid_body;
                    r.linear_param.cost_type = warp ? tipl::reg::corr : tipl::reg::mutual_info;
                    r.linear_reg(terminated);
                    if(!terminated && warp)
                        r.nonlinear_reg(terminated);
                }
                if(terminated)
                    return error_msg = "aborted",result = false,void();

                vs = tipl::to_vs(T);
                is_mni = r.It_is_mni;
            }

            I = is_label ?
                       r.template apply_warping<true,tipl::interpolation::majority>(I) :
                       r.template apply_warping<true,tipl::interpolation::linear>(I);
            auto flip_seq = tipl::io::get_flip_swap_seq(T);
            tipl::io::apply_flip_swap_seq(I,flip_seq,true);
            shape = I.shape();
            if(parts.size() > 2 && !parts[2].empty() && !seg_nat.empty())
            {
                auto seg_wp = r.template apply_warping<true,tipl::interpolation::nearest>(seg_nat);
                tipl::io::apply_flip_swap_seq(seg_wp,flip_seq,true);
                if(!(tipl::io::gz_nifti(parts[2],std::ios::out) << vs << T << is_mni << seg_wp << [&](const std::string& e){error_msg = e;}))
                    result = false;
            }
            return;
        }
        result = is_label ? tipl::command<void,tipl::majority,tipl::io::gz_nifti>(I,vs,T,is_mni,cmd,param1,error_msg) :
                            tipl::command<void,tipl::linear,tipl::io::gz_nifti>(I,vs,T,is_mni,cmd,param1,error_msg);
        shape = I.shape();
    });

    if(cmd == "segmentation" && result)
    {
        pixel_type = variant_image::int8;
        is_label = true;
    }
    if(cmd == "brain_bias_correction" && result)
    {
        pixel_type = variant_image::int8;
        is_label = false;
    }
    return result;
}
void variant_image::write_mat_image(size_t index,
                    tipl::io::gz_mat_read& mat)
{
    auto& m = mat[index];
    m.set_row_col(shape.plane_size(),shape.depth());
    apply([&](const auto& data)
    {
        using value_type = typename std::decay_t<decltype(data)>::value_type;
        std::copy(data.begin(),data.end(),m.get_data<value_type>());
    });
}

bool variant_image::read_mat_image(size_t index,
                                   tipl::io::gz_mat_read& mat)
{
    if(index >= mat.size())
        return false;
    unsigned int row(mat.rows(index)), col(mat.cols(index));
    if(row*col != shape.size())
        return false;
    if(mat[index].is_scaled())
        mat[index].convert_to<float>();

    auto read = [&](auto& I,decltype(pixel_type) type)
    {
        using value_type = typename std::decay_t<decltype(I)>::value_type;
        if(!mat[index].type_compatible<value_type>())
            return false;
        I.resize(shape);
        mat.read(index,I.begin(),I.end());
        pixel_type = type;
        return true;
    };
    return read(I_int32,int32) || read(I_int16,int16) ||
           read(I_int8,int8) || read(I_float32,float32);
}

void variant_image::change_type(decltype(pixel_type) new_type)
{
    if(new_type == pixel_type)
        return;
    apply([&](auto& I)
    {
        switch(new_type)
        {
            case int8:
                I_int8.resize(shape);
                if(pixel_type == float32)
                {
                    auto max_v = tipl::max_value(I);
                    if(max_v <= 1.0f && max_v != 0.0f)
                        tipl::multiply_constant(I,255.99f/max_v);
                    tipl::lower_threshold(I,0);
                }
                std::copy(I.begin(),I.end(),&I_int8[0]);
                break;
            case int16:
                I_int16.resize(shape);
                std::copy(I.begin(),I.end(),&I_int16[0]);
                break;
            case int32:
                I_int32.resize(shape);
                std::copy(I.begin(),I.end(),&I_int32[0]);
                break;
            case float32:
                I_float32.resize(shape);
                std::copy(I.begin(),I.end(),&I_float32[0]);
        }
        I.clear();
    });
    pixel_type = new_type;

}

bool get_compressed_image(tipl::io::dicom& dicom,tipl::image<2,short>& I)
{
    QByteArray array = QByteArray::fromRawData(dicom.compressed_buf.data(),dicom.buf_size);
    QBuffer qbuff(&array);
    QImageReader qimg;
    qimg.setDecideFormatFromContent(true);
    qimg.setDevice(&qbuff);
    QImage img;

    if(!qimg.read(&img))
    {
        dicom >> I;
        if(dicom.is_compressed)
            return tipl::error() << "unsupported transfer syntax " << dicom.encoding,false;
        return true;
    }

    QImage buf = img.convertToFormat(QImage::Format_Grayscale16);
    I.resize(tipl::shape<2>(buf.width(),buf.height()));
    for(int y = 0;y < buf.height();++y)
    {
        const ushort* line = (const ushort*)buf.scanLine(y);
        int offset = y*buf.width();
        for(int x = 0;x < buf.width();++x)
            I[offset+x] = line[x];
    }
    return true;
}
void prepare_idx(const std::filesystem::path& file_name,std::shared_ptr<tipl::io::gz_istream> in);
void save_idx(const std::filesystem::path& file_name,std::shared_ptr<tipl::io::gz_istream> in);
bool variant_image::load_from_file(const std::filesystem::path& file_name)
{
    tipl::io::dicom dicom;
    is_mni = false;
    T.identity();
    info.clear();
    if(tipl::ends_with(file_name.u8string(),{".nhdr",".nrrd"}))
    {
        tipl::io::gz_nrrd nrrd;
        if(!nrrd.load_from_file(file_name))
            return error_msg = nrrd.error_msg,false;

        shape = nrrd.size;
        pixel_type = float32;
        if(nrrd.values["type"] == "int" || nrrd.values["type"] == "unsigned int")
            pixel_type = int32;
        if(nrrd.values["type"] == "short" || nrrd.values["type"] == "unsigned short")
            pixel_type = int16;
        if(nrrd.values["type"] == "uchar")
            pixel_type = int8;

        apply([&](auto& data)
        {
            nrrd >> data;
        });

        if(!nrrd.error_msg.empty())
            return error_msg = nrrd.error_msg,false;
        nrrd.get_voxel_size(vs);
        nrrd.get_image_transformation(T);

        info.clear();
        for(const auto& iter : nrrd.values)
        {
            info += iter.first;
            info += "=";
            info += iter.second;
            info += "\n";
        }
    }
    else
    if(tipl::ends_with(file_name.u8string(),{".nii.gz",".nii",".hdr"}))
    {
        tipl::io::gz_nifti nifti;
        prepare_idx(file_name,nifti.input_stream);
        if(!nifti.open(file_name,std::ios::in))
            return error_msg = nifti.error_msg,false;
        nifti.read(vs);
        nifti.read(T);
        nifti.read(shape);
        nifti.read(is_mni);
        dim4 = nifti.dim(4);
        switch (nifti.nif_header.datatype)
        {
        case 2://DT_UNSIGNED_CHAR 2
        case 256: // DT_INT8
            pixel_type = int8;
            break;
        case 4://DT_SIGNED_SHORT 4
        case 512: // DT_UINT16
            pixel_type = int16;
            break;
        case 8://DT_SIGNED_INT 8
        case 768: // DT_UINT32
        case 1024: // DT_INT64
        case 1280: // DT_UINT64
            pixel_type = int32;
            break;
        case 16://DT_FLOAT 16
        case 64://DT_DOUBLE 64
            pixel_type = float32;
            break;
        default:
            return error_msg = "Unsupported pixel format",false;
        }
        if(std::floor(nifti.nif_header.scl_inter) != nifti.nif_header.scl_inter || nifti.nif_header.scl_inter < 0.0f ||
           std::floor(nifti.nif_header.scl_slope) != nifti.nif_header.scl_slope)
            pixel_type = float32;

        if(!apply([&](auto& data)
        {
            bool succeed = nifti.get_untouched_image(data);
            using pixel_t = typename std::decay_t<decltype(data)>::value_type;
            if constexpr(!std::is_integral_v<pixel_t>)
                std::replace_if(data.begin(),data.end(),[](auto v){return std::isnan(v);},pixel_t(0));
            else if(nifti.nif_header.datatype == 4 || nifti.nif_header.datatype == 8 || nifti.nif_header.datatype == 256)
            {
                auto signed_view = tipl::make_image(reinterpret_cast<std::make_signed_t<pixel_t>*>(data.data()),data.shape());
                tipl::lower_threshold(signed_view,0);
            }
            return succeed;
        }))
            return error_msg = nifti.error_msg,false;
        if(dim4 == 1)
            save_idx(file_name,nifti.input_stream);
        std::ostringstream out;
        out << nifti;
        info = out.str();
    }
    else
        if(dicom.load_from_file(file_name))
        {
            std::string info_;
            pixel_type = int16;
            dicom >> std::tie(vs,info_,I_int16);
            shape = I_int16.shape();
            if(dicom.is_compressed)
            {
                tipl::image<2,short> I;
                if(!get_compressed_image(dicom,I))
                    return error_msg = "Unsupported transfer syntax " + dicom.encoding,false;
                I_int16.resize(shape);
                std::copy_n(I.begin(),std::min<size_t>(I.size(),shape.size()),I_int16.begin());
            }

            if(dicom_dictionary.empty())
            {
                QFile data(":/data/dicom_tag.txt");
                if (data.open(QIODevice::ReadOnly | QIODevice::Text))
                {
                    QTextStream in(&data);
                    while (!in.atEnd())
                    {
                        QStringList list = in.readLine().split('\t');
                        if(list.size() < 3)
                            continue;
                        std::string value = list[2].toStdString();
                        std::replace(value.begin(),value.end(),' ','_');
                        dicom_dictionary[list[0].toStdString()] = value;
                    }
                }
            }
            std::ostringstream out;
            std::istringstream in(info_);
            std::string line;
            while(std::getline(in,line))
            {

                for(size_t pos = 0;(pos = line.find('(',pos)) != std::string::npos;++pos)
                {
                    std::string tag = line.substr(pos,11);
                    if(tag.length() != 11)
                        continue;
                    std::string tag2 = tag;
                    tag2[3] = 'x';
                    tag2[4] = 'x';
                    auto iter = dicom_dictionary.find(tag);
                    if(iter == dicom_dictionary.end())
                        iter = dicom_dictionary.find(tag2);
                    if(iter != dicom_dictionary.end())
                        line.replace(pos,11,tag+iter->second);
                }
                out << line << std::endl;
            }
            info_ = out.str();
            info = info_.c_str();
        }
        else
            if(tipl::ends_with(file_name.u8string(),"2dseq"))
            {
                tipl::io::bruker_2dseq seq;
                if(!seq.load_from_file(file_name))
                    return error_msg = seq.error_msg,false;
                pixel_type = float32;
                shape = seq.get_image().shape();
                I_float32 = seq.get_image();
                seq.get_voxel_size(vs);
            }
            else
                return error_msg = "unsupported file format",false;

    tipl::out() << "dim: " << shape << " " << dim4 << " vs: " << vs;
    apply([this](auto& I)
    {
        if(tipl::is_label_image(I))
            is_label = true;
    });
    return true;
}
tipl::const_pointer_image<3,unsigned char> handle_mask(tipl::io::gz_mat_read& mat_reader);
template<typename slice_type>
void show_slice(slice_type&& slice)
{
    while(slice.width() > 64)
        tipl::downsampling(slice);
    float max_v = tipl::max_value(slice);
    float threshold1 = 0.2f * max_v;
    float threshold2 = 0.4f * max_v;
    float threshold3 = 0.6f * max_v;
    float threshold4 = 0.8f * max_v;
    // Print upper border
    for (int y = 0, pos = 0; y < slice.height(); ++y)
    {
        std::string line;
        for (int x = 0; x < slice.width(); ++x, ++pos)
        {
            float value = slice[pos];
            if (value < threshold1) line += " "; // black
            else if (value < threshold2) line += "▒"; // dark gray
            else if (value < threshold3) line += "▓"; // medium gray
            else if (value < threshold4) line += "▓"; // light gray
            else line += "█"; // white
        }
        tipl::out() << line;
    }
}
template<typename value_type>
void show_slice(tipl::io::gz_mat_read& mat_reader,const char* name)
{
    if(!mat_reader.has(name))
        return;
    tipl::shape<3> dim;
    if(!mat_reader.read_pointer("dimension",dim))
        return;
    if(mat_reader.has("mask"))
        handle_mask(mat_reader);
    const value_type* buffer = nullptr;
    if(!mat_reader.read(name,buffer))
        return;
    show_slice(tipl::image<2,float>(tipl::make_image(buffer,dim).slice_at(dim[2]/2)));
}
bool modify_fib(tipl::io::gz_mat_read& mat_reader,
                const std::string& cmd,
                const std::string& param);
extern std::vector<std::filesystem::path> iso_template_list,t1w_template_list,t2w_template_list;
int img(tipl::program_option<tipl::out>& po)
{
    auto get_param = [](std::string& cmd,bool comma_first)
    {
        auto pos = comma_first ? cmd.find_first_of(",:") : cmd.find(':');
        auto param = pos == std::string::npos ?
                         std::string() : cmd.substr(pos+1);
        if(pos != std::string::npos)
            cmd.resize(pos);
        return param;
    };
    std::string source(po.get_file("source",".nii.gz")),info;
    std::filesystem::path output = po.get("output");
    if(std::filesystem::is_directory(output))
        output = output/std::filesystem::path(source).filename();

    if((!po.has("overwrite") || !po.get("overwrite",0)) && po.has("output") && std::filesystem::exists(output))
        return tipl::out() << "output exist, skipping",0;


    if(tipl::ends_with(source,{".fib.gz",".fz",".src.gz",".sz",".mz",".dz",".nz"}))
    {
        tipl::io::gz_mat_read mat_reader;
        if(!mat_reader.load_from_file(source))
            return tipl::error() << mat_reader.error_msg,1;

        show_slice<float>(mat_reader,"fa0");
        show_slice<float>(mat_reader,"image0");

        for(unsigned int index = 0;index < mat_reader.size();++index)
            tipl::out() << mat_reader[index].get_info();


        for(auto& cmd : tipl::split(po.get("cmd"),'+'))
        {
            auto param = get_param(cmd,false);
            if(!modify_fib(mat_reader,cmd,param))
                return tipl::error() << mat_reader.error_msg,1;
        }
        if(po.has("output"))
        {
            if(!modify_fib(mat_reader,"save",output.u8string()))
                return tipl::error() << mat_reader.error_msg,1;
        }
        return 0;
    }

    variant_image var_image;
    if(!var_image.load_from_file(source))
        return tipl::error() << var_image.error_msg,1;
    tipl::shape<4> dim4;
    if(var_image.dim4 > 1)
    {
        dim4 = tipl::shape<4>(var_image.shape[0],var_image.shape[1],var_image.shape[2],var_image.dim4);
        tipl::progress prog("loading 4d nifti");
        tipl::io::gz_nifti nifti;
        prepare_idx(source,nifti.input_stream);
        if(!nifti.open(source,std::ios::in))
            return tipl::error() << nifti.error_msg,1;

        if(!var_image.apply([&](auto& I)
        {
            I.resize(var_image.shape = tipl::shape<3>(I.width(),I.height(),I.depth()*var_image.dim4));
            return nifti.save_to_buffer(I.data(),dim4.size()) ? true : (tipl::error() << nifti.error_msg,false);
        }))
            return 1;
    }

    {
        tipl::progress prog("run command");
        for(auto& cmd : tipl::split(po.get("cmd","info"),'+'))
        {
            auto param = get_param(cmd,true);
            const std::string cmd_log = param.empty() ? cmd : cmd+","+param;
            if(cmd == "brain_extraction" || cmd == "segmentation" || cmd == "deface" || cmd == "brain_reg" || cmd == "brain_bias_correction")
            {
                std::string model = po.has("model") ? po.get("model") : (cmd == "brain_reg" ? std::string() : param);
                std::string extra;
                if(cmd == "brain_bias_correction")
                {
                    if(po.has("model"))
                        extra = param;
                    else
                    {
                        auto sep = model.find(',');
                        if(sep == std::string::npos)
                        {
                            sep = model.rfind(':');
                            if(sep <= 1)
                                sep = std::string::npos;
                        }
                        if(sep != std::string::npos)
                        {
                            extra = model.substr(sep+1);
                            model.resize(sep);
                        }
                    }
                }
                if(model.empty())
                {
                    tipl::out() << "please specify model name using --model=[model file path], available models:";
                    for(const auto& each : unet_http)
                        for(const auto& each2 : each)
                            tipl::out() << tipl::remove_all_suffix(std::filesystem::path(each2).filename().string());
                    return 0;
                }
                if(cmd == "brain_reg")
                {
                    if(param.empty())
                        return tipl::error() << "please specify target template for brain_reg",1;
                    param += "\n"+model+(po.has("output_seg") ? "\n"+po.get("output_seg") : std::string());
                }
                else if(cmd == "brain_bias_correction")
                    param = extra.empty() ? std::move(model) : model+"\n"+extra;
                else
                    param = std::move(model);
            }
            if(cmd == "info")
            {
                var_image.apply([&](auto& I)
                {
                    show_slice(tipl::image<2,float>(I.slice_at(var_image.shape.depth()/2)));
                });
                tipl::out() << var_image.info;
                continue;
            }
            tipl::out() << cmd_log;
            if(!var_image.command(cmd,param))
                return tipl::error() << var_image.error_msg,1;
        }
    }

    if(po.has("output"))
    {
        if(var_image.dim4 > 1)
        {
            if(!var_image.apply([&](auto& I)->bool
            {
                return tipl::io::gz_nifti(output,std::ios::out) << var_image.bind(tipl::make_image(I.data(),dim4));
            }))
                return tipl::error() << "cannot write to " << output,1;
        }
        else
        {
            if(!var_image.command("save",output.u8string()))
                return tipl::error() << var_image.error_msg,1;
        }
    }
    return 0;
}



