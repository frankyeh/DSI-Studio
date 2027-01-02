#include <filesystem>
#include <unordered_set>
#include <QCoreApplication>
#include <QFileInfo>
#include <QDateTime>

#include "fib_data.hpp"
#include "tessellated_icosahedron.hpp"
#include "tract_model.hpp"
#include "roi.hpp"
#include "cmd/img.hpp"

extern std::vector<std::string> template_name_list;
extern std::vector<std::filesystem::path> qa_template_list,iso_template_list,t1w_template_list,t2w_template_list,wm_template_list,fib_template_list,tract_template_list;
bool odf_data::read(fib_data& fib)
{
    if(!odf_map.empty())
        return true;
    if(!fib.has_odfs())
        return false;
    tipl::progress prog("reading odf data");
    unsigned int row,col;
    odf_map.clear();
    odf_map.resize(fib.dim);
    const float* odf_buf = nullptr;
    for(size_t i = 0,si = 0;prog(0,1) && fib.mat_reader.read("odf"+std::to_string(i),row,col,odf_buf);++i)
        for(size_t j = 0;j < col;++j,++si,odf_buf += row)
            odf_map[fib.mat_reader.si2vi[si]] = odf_buf;
    return !prog.aborted();
}
void slice_model::get_minmax(void)
{
    if(max_value != 0.0f)
        return;
    if(!get_image().data() || name == "dti_fa" || name == "qa" || name == "fa") // e.g., fa, qa
    {
        contrast_min = min_value = 0.0f;
        contrast_max = max_value = 1.0f;
        return;
    }
    float slope;
    if(handle && handle->mat_reader.has(name) &&
       handle->mat_reader[handle->mat_reader.index_of(name)].get_sub_data(name+".inter",min_value) &&
       handle->mat_reader[handle->mat_reader.index_of(name)].get_sub_data(name+".slope",slope))
    {
        max_value = min_value + 255.99f*slope;
        tipl::out() << "min: " << min_value << " max:" << max_value;
    }
    else
        tipl::minmax_value(image_data.begin(),image_data.end(),min_value,max_value);
    if(std::isnan(min_value) || std::isinf(min_value) ||
       std::isnan(max_value) || std::isinf(max_value))
    {
        min_value = 0.0f;
        max_value = 1.0f;
    }
    contrast_min = (min_value >= 0.0f ? 0: min_value);
    contrast_max = max_value;
    if(image_data.size() < 256*256*256 && contrast_min != contrast_max)
        contrast_max = min_value+(tipl::segmentation::otsu_median(image_data)-min_value)*2.0f;
    v2c.set_range(contrast_min,contrast_max);
    v2c.two_color(min_color,max_color);
}
void slice_model::get_slice(
               unsigned char d_index,unsigned int pos,
               tipl::color_image& show_image)
{
    v2c.convert(tipl::volume2slice(get_image(),d_index,pos),show_image);
}
void normalize_data_by_iso(const float* iso_ptr,float* out_data_ptr,size_t n);

bool slice_model::optional(void)
{
    if(image_data.data() ||
       (handle && handle->mat_reader.has(name)) ||
       name == "qir") // if already have data, then not optional
        return false;
    if(name == "vol" && handle &&
       (handle->is_mni || std::filesystem::exists(handle->get_mapping_file_name()))) // vol already have normalization
        return false;
    return true;
}

tipl::const_pointer_image<3,float> slice_model::get_image(void)
{
    std::lock_guard<std::mutex> lock(get_image_mutex);
    if(!image_data.data() && handle)
    {
        max_value = 0.0f;
        if(handle->mat_reader.has(name))
        {
            bool restore_show_prog = false;
            if(tipl::is_main_thread() && tipl::show_prog)
            {
                tipl::show_prog = false;
                restore_show_prog = true;
            }
            image_data = tipl::make_image(handle->mat_reader.read_as_type<float>(name),handle->dim);
            if(restore_show_prog)
                tipl::show_prog = true;
        }
        else
        {
            image_buffer.resize(handle->dim);
            image_data = image_buffer.alias();

            if(name == "qir")
            {
                std::copy_n(handle->dir.fa[0],image_buffer.size(),image_buffer.data());
                auto iso_index = handle->get_name_index("iso");
                if(iso_index < handle->slices.size())
                {
                    tipl::out() << "compute qir from qa and iso";
                    normalize_data_by_iso(handle->slices[iso_index]->get_image().data(),image_buffer.data(),image_buffer.size());
                }
            }

            if(name == "vol")
            {
                float volume_ratio = std::fabs(handle->trans_to_mni.det());
                if(handle->map_to_mni() && !handle->t2s.empty())
                {
                    auto J = tipl::jacobian_determinant(handle->t2s);
                    tipl::compose_mapping(J,handle->s2t,image_buffer);
                    double sum = 0.0;
                    size_t sum_count = 0;
                    for(size_t i = 0;i < image_buffer.size();++i)
                        if(handle->dir.fa[0][i] != 0.0)
                        {
                            sum += image_buffer[i];
                            ++sum_count;
                        }
                    if(sum != 0.0f)
                        image_buffer *= double(sum_count)/sum;
                    for(size_t i = 0;i < image_buffer.size();++i)
                        if(handle->dir.fa[0][i] == 0.0)
                            image_buffer[i] = 1.0f;
                }
            }
        }


        tipl::out() << name << " loaded" << std::endl;
    }
    return image_data;
}

void slice_model::get_image_in_dwi(tipl::image<3>& I)
{
    if(iT != tipl::identity_matrix())
        tipl::resample(get_image(),I,iT);
    else
        I = get_image();
}

extern float odf8_vec[642][3];
extern unsigned short odf8_face[1280][3];

std::vector<float> get_outlier_limited_iso(const float* iso_ptr, size_t n);
bool fiber_directions::add_data(fib_data& fib)
{
    tipl::progress prog("loading image volumes");
    auto& mat_reader = fib.mat_reader;
    dim = fib.dim;

    unsigned int row,col;

    // odf_vertices
    {
        const float* odf_buffer;
        if (mat_reader.read("odf_vertices",row,col,odf_buffer))
        {
            odf_table.resize(col);
            for (unsigned int index = 0;index < odf_table.size();++index,odf_buffer += 3)
            {
                odf_table[index][0] = odf_buffer[0];
                odf_table[index][1] = odf_buffer[1];
                odf_table[index][2] = odf_buffer[2];
            }
            half_odf_size = col / 2;
        }
        else
        {
            odf_table.resize(642);
            for (unsigned int index = 0;index < odf_table.size();++index)
            {
                odf_table[index][0] = odf8_vec[index][0];
                odf_table[index][1] = odf8_vec[index][1];
                odf_table[index][2] = odf8_vec[index][2];
            }
            half_odf_size = 321;
        }
    }
    // odf_faces
    {
        const unsigned short* odf_buffer;
        if(mat_reader.read("odf_faces",row,col,odf_buffer))
        {
            odf_faces.resize(col);
            for (unsigned int index = 0;index < odf_faces.size();++index,odf_buffer += 3)
            {
                odf_faces[index][0] = odf_buffer[0];
                odf_faces[index][1] = odf_buffer[1];
                odf_faces[index][2] = odf_buffer[2];
            }
        }
        else
        {
            odf_faces.resize(1280);
            for (unsigned int index = 0;index < odf_faces.size();++index)
            {
                odf_faces[index][0] = odf8_face[index][0];
                odf_faces[index][1] = odf8_face[index][1];
                odf_faces[index][2] = odf8_face[index][2];
            }
        }
    }

    // initiate num fiber
    for (unsigned int i = 0; i < 9; ++i)
        if (!mat_reader.has("fa" + std::to_string(i)))
        {
            if (i == 0)
            {
                error_msg = "Invalid FIB format: cannot find fa0 matrix";
                return false;
            }
            fa.resize(i);
            findex.resize(i);
            num_fiber = i;
            break;
        }

    // The first entry must be "fa", and we read the pointers from mat_reader
    {
        index_name_data.push_back({num_fiber == 1 ? "fa" : "qa", fa});
        for (unsigned int j = 0; j < num_fiber; ++j)
            if (!mat_reader.read("fa" + std::to_string(j), index_name_data.back().second[j]))
                return (error_msg = mat_reader.error_msg, false);
    }


    if(num_fiber > 1 && !fib.db.has_db() && mat_reader.has("iso")) // create qir
    {
        size_t s = dim.size();
        const float* iso_ptr = nullptr;
        unsigned int r,c;
        if (!mat_reader.read("iso", r, c, iso_ptr))
            return (error_msg = mat_reader.error_msg, false);
        if(r*c == s)
        {
            std::vector<float> inv_iso = get_outlier_limited_iso(iso_ptr, s);
            fa_buf.resize(num_fiber);
            index_name_data.push_back({"qir", std::vector<const float*>(num_fiber)});
            tipl::par_for(num_fiber, [&](unsigned int j)
            {
                fa_buf[j].resize(s);
                std::copy_n(index_name_data[0].second[j], s, fa_buf[j].data());
                tipl::multiply(fa_buf[j].data(), fa_buf[j].data() + s, inv_iso.data());
                index_name_data.back().second[j] = fa_buf[j].data();
            });
        }
    }


    std::unordered_set<std::string> handled;
    handled.insert("fa");
    std::vector<std::string> other_indices;
    for (unsigned int i = 0; prog(i,mat_reader.size()); ++i)
    {
        std::string name = mat_reader[i].name;
        size_t sz = mat_reader.cols(i) * mat_reader.rows(i);
        if ((sz != dim.size() && sz != dim.size() * 3) || name == "mask" || tipl::begins_with(name, "subjects"))
            continue;

        char last_ch = name.back();
        if (last_ch < '0' || last_ch > '9')
        {
            other_indices.push_back(name);
            continue;
        }

        std::string prefix = name.substr(0, name.length() - 1);
        if (handled.count(prefix))
            continue;

        bool complete = true;
        for (unsigned int j = 0; j < num_fiber; ++j)
            if (!mat_reader.has(prefix + std::to_string(j)))
                complete = false;

        if (!complete)
        {
            other_indices.push_back(name);
            continue;
        }

        handled.insert(prefix);
        if (prefix == "index")
        {
            for (unsigned int j = 0; j < num_fiber; ++j)
                if (!mat_reader.read(prefix + std::to_string(j), findex[j]))
                    return (error_msg = mat_reader.error_msg, false);
        }
        else if (prefix == "dir")
        {
            dir.resize(num_fiber);
            for (unsigned int j = 0; j < num_fiber; ++j)
                if (!mat_reader.read(prefix + std::to_string(j), dir[j]))
                    return (error_msg = mat_reader.error_msg, false);
        }
        else if (prefix == "fixel") // 16-bit fiber axes decoded into dir
        {
            dir.resize(num_fiber);
            dir_buf.resize(num_fiber);
            for (unsigned int j = 0; j < num_fiber; ++j)
            {
                const unsigned short* code = nullptr;
                if (!mat_reader.read(prefix + std::to_string(j), code))
                    return (error_msg = mat_reader.error_msg, false);
                dir_buf[j].resize(dim.size()*3);
                tipl::par_for(dim.size(),[&](size_t i)
                {
                    std::copy_n(decode_fixel(code[i]).begin(),3,dir_buf[j].begin()+i*3);
                });
                dir[j] = dir_buf[j].data();
            }
        }
        else
        {
            index_name_data.push_back({prefix, std::vector<const float*>(num_fiber)});
            for (unsigned int j = 0; j < num_fiber; ++j)
                if (!mat_reader.read(prefix + std::to_string(j), index_name_data.back().second[j]))
                    return (error_msg = mat_reader.error_msg, false);
        }
    }
    if (!fib.is_mni)
        other_indices.push_back("vol");

    std::vector<std::string> fiber_metrics;
    for(const auto& each : index_name_data)
    {
        fib.slices.push_back(std::make_shared<slice_model>(each.first, each.second[0],dim));
        fiber_metrics.push_back(each.first);
    }
    for(const auto& each : other_indices)
        fib.slices.push_back(std::make_shared<slice_model>(each,&fib));
    tipl::out() << "fiber metrics: " << tipl::merge(fiber_metrics,',');
    tipl::out() << "voxel metrics: " << tipl::merge(other_indices,',');
    set_tracking_index(0);
    return num_fiber;
}

bool fiber_directions::set_tracking_index(int new_index)
{
    if(new_index >= index_name_data.size() || new_index < 0)
        return false;
    fa = index_name_data[new_index].second;
    fa_otsu = tipl::segmentation::otsu_threshold(tipl::make_image(fa[0],dim));
    cur_index = new_index;
    return true;
}
bool fiber_directions::set_tracking_index(const std::string& name)
{
    return set_tracking_index(
                std::distance(index_name_data.begin(),
                    std::find_if(index_name_data.begin(),index_name_data.end(),[&](const auto& ptr){return ptr.first == name;})));
}


tipl::vector<3> fiber_directions::get_fib(size_t space_index,unsigned int order) const
{
    if(!dir.empty())
        return tipl::vector<3>(dir[order] + space_index + space_index + space_index);
    if(order >= findex.size())
        return odf_table[0];
    return odf_table[findex[order][space_index]];
}

float fiber_directions::get_track_specific_metrics(size_t space_index,
                         const std::vector<const float*>& metrics,
                         const tipl::vector<3,float>& dir) const
{
    if(fa[0][space_index] == 0.0f)
        return 0.0;
    unsigned char fib_order = 0;
    float max_value = std::abs(cos_angle(dir,space_index,0));
    for (unsigned char index = 1;index < uint8_t(fa.size());++index)
    {
        if (fa[index][space_index] == 0.0f)
            continue;
        float value = cos_angle(dir,space_index,index);
        if (-value > max_value)
        {
            max_value = -value;
            fib_order = index;
        }
        else
            if (value > max_value)
            {
                max_value = value;
                fib_order = index;
            }
    }
    return metrics[fib_order][space_index];
}

void tracking_data::read(std::shared_ptr<fib_data> fib)
{
    dim = fib->dim;
    vs = fib->vs;
    odf_table = fib->dir.odf_table;
    num_fiber = uint8_t(fib->dir.num_fiber);
    fa = fib->dir.fa;
    fa_otsu = fib->dir.fa_otsu;
    dt_fa = fib->dir.dt_fa;
    findex = fib->dir.findex;
    dir = fib->dir.dir;
    if(!fib->dir.index_name_data.empty())
        threshold_name = fib->dir.get_threshold_name();
    if(!dt_fa.empty())
        dt_metrics= fib->dir.dt_metrics;
}

fib_data::fib_data(tipl::shape<3> dim_,tipl::vector<3> vs_):dim(dim_),vs(vs_)
{
    tipl::io::initial_nifti_srow(trans_to_mni,dim,vs);
}

fib_data::fib_data(tipl::shape<3> dim_,tipl::vector<3> vs_,const tipl::matrix<4,4>& trans_to_mni_):
    dim(dim_),vs(vs_),trans_to_mni(trans_to_mni_)
{}

bool load_fib_from_tracks(const std::filesystem::path& file_name,
                          tipl::image<3>& I,
                          tipl::vector<3>& vs,
                          tipl::matrix<4,4>& trans_to_mni);
void prepare_idx(const std::filesystem::path& file_name,std::shared_ptr<tipl::io::gz_istream> in);
void save_idx(const std::filesystem::path& file_name,std::shared_ptr<tipl::io::gz_istream> in);
bool fib_data::load_from_file(const std::filesystem::path& file_name)
{
    auto file_name_str = file_name.u8string();
    if(!std::filesystem::exists(file_name))
        return error_msg = "file not exist: " + file_name_str,false;

    tipl::progress prog("open",file_name_str);
    tipl::image<3> I;
    tipl::io::gz_nifti header;
    fib_file_name = file_name;
    if(tipl::ends_with(file_name_str,{".nii",".nii.gz"}) && header.open(file_name,std::ios::in))
    {
        if(header.dim(4) == 3)
        {
            tipl::image<3> x,y,z;
            header >> vs >> trans_to_mni >> x >> y >> z;
            dim = x.shape();
            dir.findex_buf.resize(1);
            dir.findex_buf[0].resize(x.size());
            dir.fa_buf.resize(1);
            dir.fa_buf[0].resize(x.size());
            dir.findex = {dir.findex_buf[0].data()};
            dir.fa = {dir.fa_buf[0].data()};

            dir.index_name_data.push_back({"fiber",dir.fa});
            tessellated_icosahedron ti;
            dir.odf_faces = ti.faces;
            dir.odf_table = ti.vertices;
            dir.half_odf_size = ti.half_vertices_count;
            tipl::par_for(x.size(),[&](int i)
            {
                tipl::vector<3> v(-x[i],y[i],z[i]);
                float length = v.length();
                if(length == 0.0f)
                    return;
                v /= length;
                dir.fa_buf[0][i] = length;
                dir.findex_buf[0][i] = ti.discretize(v);
            });

            slices.push_back(std::make_shared<slice_model>("fiber",dir.fa[0],dim));
            match_template();
            tipl::out() << "NIFTI file loaded" << std::endl;
            return true;
        }
        else
        if(header.dim(4) && header.dim(4) % 3 == 0)
        {
            uint32_t num_fiber = header.dim(4)/3;
            for(uint32_t i = 0;i < num_fiber;++i)
            {
                tipl::image<3> x,y,z;
                header >> x >> y >> z >> vs >> trans_to_mni;
                if(i == 0)
                {
                    dim = x.shape();
                    dir.num_fiber = num_fiber;
                    dir.findex_buf.resize(num_fiber);
                    dir.fa_buf.resize(num_fiber);
                    dir.findex.resize(num_fiber);
                    dir.fa.resize(num_fiber);
                    for(size_t j = 0;j < num_fiber;++j)
                    {
                        dir.findex_buf[j].resize(x.size());
                        dir.findex[j] = dir.findex_buf[i].data();
                        dir.fa_buf[j].resize(x.size());
                        dir.fa[j] = dir.fa_buf[i].data();
                    }
                }
                tessellated_icosahedron ti;
                dir.odf_faces = ti.faces;
                dir.odf_table = ti.vertices;
                dir.half_odf_size = ti.half_vertices_count;
                tipl::par_for(x.size(),[&](uint32_t j)
                {
                    tipl::vector<3> v(x[j],y[j],-z[j]);
                    float length = float(v.length());
                    if(length == 0.0f || std::isnan(length))
                        return;
                    v /= length;
                    dir.fa_buf[i][j] = length;
                    dir.findex_buf[i][j] = short(ti.discretize(v));
                });

            }
            dir.index_name_data.push_back({"fiber",dir.fa});
            slices.push_back(std::make_shared<slice_model>("fiber",dir.fa[0],dim));
            match_template();
            tipl::out() << "NIFTI file loaded" << std::endl;
            return true;
        }
        else
        {
            header >> vs >> trans_to_mni >> is_mni >> I;
        }
    }
    else
    if(file_name.filename().string() == "2dseq")
    {
        tipl::io::bruker_2dseq bruker_header;
        if(!bruker_header.load_from_file(file_name))
            return error_msg = "Invalid 2dseq format",false;
        bruker_header.get_image().swap(I);
        bruker_header.get_voxel_size(vs);
        tipl::io::initial_nifti_srow(trans_to_mni,I.shape(),vs);
        std::ostringstream out;
        out << "Image resolution is (" << vs[0] << "," << vs[1] << "," << vs[2] << ")." << std::endl;
        report = out.str();
    }
    else
        if(tipl::ends_with(file_name_str,{".trk.gz",".trk",".tck",".tt.gz",".trx"}) && !load_fib_from_tracks(file_name_str,I,vs,trans_to_mni))
            return error_msg = "Invalid track format",false;

    if(!I.empty())
    {
        dim = I.shape();
        dir.fa_buf.resize(1);
        dir.fa_buf[0].swap(I.buf());

        dir.findex_buf.resize(1);
        dir.findex_buf[0].resize(dir.fa_buf[0].size());
        dir.findex = {dir.findex_buf[0].data()};
        dir.fa = {dir.fa_buf[0].data()};
        auto n = file_name.filename().stem().stem().u8string();
        dir.index_name_data.push_back({n,{dir.fa_buf[0].data()}});
        slices.push_back(std::make_shared<slice_model>(n, dir.fa_buf[0].data(), dim));
        slices[0]->max_value = 0.0;// this allows calculating the min and max contrast
        trackable = false;
        tipl::out() << "dim: " << dim << " vs: " << vs;
        tipl::out() << "trans: " << trans_to_mni;
        tipl::out() << (is_mni ? "image treated as MNI-space image." : "image treated used as subject-space image");
        match_template();
        return true;
    }


    prepare_idx(file_name,mat_reader.in);
    if(mat_reader.in->has_access_points())
    {
        mat_reader.delay_read = true;
        mat_reader.in->buffer_all = false;
    }
    if (!mat_reader.load_from_file(file_name,prog))
    {
        error_msg = mat_reader.error_msg;
        return false;
    }
    save_idx(file_name,mat_reader.in);


    if(!load_from_mat())
        return false;

    return true;
}
bool fib_data::correct_bias_field(void)
{
    if(tipl::contains(report,"bias field"))
        return true;
    unsigned int r = 0,c = 0;
    const float* iso_ptr = mat_reader.read_as_type<float>("iso",r,c);
    if(!iso_ptr || size_t(r)*size_t(c) != dim.size())
        return false;
    tipl::progress prog("correct bias field");
    tipl::image<3> bias_field;
    if(!tipl::filter::estimate_bias_field(tipl::make_image(iso_ptr,dim),bias_field,vs) || prog.aborted())
        return false;
    tipl::par_for(bias_field.size(),[&](size_t i){bias_field[i] = std::exp(-bias_field[i]);});

    std::vector<std::string> names{"iso"};
    if(!dir.index_name_data.empty() && dir.index_name_data[0].first == "qa")
        for(unsigned int j = 0;j < dir.num_fiber;++j)
            names.push_back("fa"+std::to_string(j));
    for(const auto& each : slices)
        if(tipl::contains(each->name,{"rdi"}) && mat_reader.has(each->name))
            names.push_back(each->name);

    for(const auto& name : names)
    {
        const float* p = mat_reader.read_as_type<float>(name,r,c);
        if(!p || size_t(r)*size_t(c) != dim.size())
            continue;
        tipl::make_image(const_cast<float*>(p),dim) *= bias_field;
        auto& mat = mat_reader[name];
        if(mat.data_buf.data() != reinterpret_cast<const unsigned char*>(p))
        {
            if(mat.rows == 1 && mat.cols == mat_reader.si2vi.size())
                std::tie(mat.rows,mat.cols) = std::make_pair(mat_reader.mask_rows,mat_reader.mask_cols);
            mat.type = tipl::io::mat_type_info<float>::type;
            mat.sub_data.clear();
            mat.data_buf = mat.converted_data_buf;
        }
    }
    for(const auto& each : slices)
        each->max_value = each->min_value = 0.0f;
    dir.set_tracking_index(dir.cur_index);
    report += " The bias field was corrected.";
    return true;
}

bool fib_data::save_slice(const std::string& index_name,const std::string& file_name,bool to_mni)
{
    error_msg = "cannot save file " + file_name;
    if(index_name == "fiber" || index_name == "dirs") // command line exp use "dirs"
    {
        tipl::image<4,float> buf(dim.expand(3*uint32_t(dir.num_fiber)));
        for(unsigned int j = 0,index = 0;j < dir.num_fiber;++j)
        for(int k = 0;k < 3;++k)
        for(size_t i = 0,sz = dim.size();i < sz;++i,++index)
            buf[index] = dir.get_fib(i,j)[k];
        return tipl::io::gz_nifti(file_name,std::ios::out) << bind(buf);
    }
    if(index_name.length() == 4 && index_name.substr(0,3) == "dir" && index_name[3]-'0' >= 0 && index_name[3]-'0' < int(dir.num_fiber))
    {
        tipl::image<4,float> buf(dim.expand(3));
        unsigned char dir_index = uint8_t(index_name[3]-'0');
        for(unsigned int j = 0,ptr = 0;j < 3;++j)
        for(size_t index = 0,sz = dim.size();index < sz;++index,++ptr)
            if(dir.fa[dir_index][index] > 0.0f)
                buf[ptr] = dir.get_fib(index,dir_index)[j];
        return tipl::io::gz_nifti(file_name,std::ios::out) << bind(buf);
    }
    if(index_name == "odfs")
    {
        odf_data odf;
        if(!odf.read(*this))
        {
            error_msg = odf.error_msg;
            return false;
        }
        tipl::image<4,float> buf(dim.expand(dir.half_odf_size));
        for(size_t pos = 0,sz = dim.size();pos < sz;++pos)
        {
            auto* ptr = odf.get_odf_data(pos);
            if(ptr!= nullptr)
                std::copy_n(ptr,dir.half_odf_size,buf.begin()+int64_t(pos)*dir.half_odf_size);
        }
        return tipl::io::gz_nifti(file_name,std::ios::out) << bind(buf);
    }
    size_t index = get_name_index(index_name);
    if(index >= slices.size())
    {
        error_msg = "cannot find metrics " + index_name;
        return false;
    }

    if(index_name == "color")
    {
        tipl::image<3,tipl::rgb> buf(dim);
        for(int z = 0;z < buf.depth();++z)
        {
            tipl::color_image I;
            slices[index]->get_slice(uint8_t(2),uint32_t(z),I);
            std::copy(I.begin(),I.end(),buf.begin()+size_t(z)*buf.plane_size());
        }
        return tipl::io::gz_nifti(file_name,std::ios::out) << bind(buf);
    }


    if(tipl::ends_with(file_name,".mat"))
    {
        tipl::io::mat_write file(file_name);
        if(!file)
        {
            error_msg = "cannot save file " + file_name;
            return false;
        }
        file << slices[index]->get_image();
        return true;
    }
    else
    {
        tipl::image<3> buf(slices[index]->get_image());
        if(to_mni)
        {
            if(get_sub2temp_mapping().empty() || t2s.empty())
            {
                error_msg += "cannot save file to the template space due to empty mapping matrix";
                return false;
            }
            tipl::out() << "save " << slices[index]->name << " to template space at " << file_name;
            auto J = tipl::compose_mapping(slices[index]->get_image(),t2s);
            bool is_mni = true;
            return tipl::io::gz_nifti(file_name,std::ios::out)
                    << template_vs << template_to_mni << is_mni << J
                    << [&](const std::string& e){tipl::error() << (error_msg = e);};
        }
        if(slices[index]->get_image().shape() != dim)
            buf = tipl::resample<tipl::interpolation::cubic>(buf,dim,slices[index]->iT);
        return tipl::io::gz_nifti(file_name,std::ios::out) << bind(buf);
    }
}

extern int fixel_ver,src_ver;
bool check_fib_dim_vs(tipl::io::gz_mat_read& mat_reader,
                      tipl::shape<3>& dim,tipl::vector<3>& vs,tipl::matrix<4,4>& trans,bool& is_mni)
{
    int this_fib_ver(0);
    if(mat_reader.has("version") && (this_fib_ver = mat_reader.read_as_value<int>("version")) >
                                    (mat_reader.has("fa0") ? fixel_ver : src_ver))
    {
        mat_reader.error_msg = "Incompatible format. please update DSI Studio to open this new format file.";
        return false;
    }
    if (!mat_reader.read_pointer("dimension",dim))
    {
        mat_reader.error_msg = "cannot find dimension matrix";
        return false;
    }
    if(!dim.size())
    {
        mat_reader.error_msg = "invalid dimension";
        return false;
    }
    if (!mat_reader.read_pointer("voxel_size",vs))
    {
        mat_reader.error_msg = "cannot find voxel size matrix";
        return false;
    }
    // older version of gqi.fz does not have trans matrix
    if(!mat_reader.read_pointer("trans",trans))
        tipl::io::initial_nifti_srow(trans,dim,vs);
    if(!is_mni)
    {
        // now decide whether the fib is qsdr
        // in fib version >= 202504, qsdr fib == has R2 (all .fz file will have "trans" matrix now)
        if(this_fib_ver >= 202504)
        {
            if(mat_reader.has("R2"))
                is_mni = true;
        }
        else
        {
            if(mat_reader.has("trans") && mat_reader.has("report")
                && tipl::contains(mat_reader.read<std::string>("report"),"q-space diffeomorphic"))
                is_mni = true;
        }
    }
    tipl::out() << "fib_ver: " << this_fib_ver << " dim: " << dim << " vs: " << vs <<  " qsdr: " << (is_mni ? "yes" : "no");
    tipl::out() << "trans: " << trans;
    return true;
}
tipl::const_pointer_image<3,unsigned char> handle_mask(tipl::io::gz_mat_read& mat_reader)
{
    const unsigned char* mask_ptr = nullptr;
    tipl::shape<3> dim;
    if(mat_reader.read_pointer("dimension",dim) &&
       !mat_reader.read("mask",mask_ptr))
    {
        auto mask_mat = std::make_shared<tipl::io::mat_matrix>("mask",uint8_t(0),uint32_t(dim.plane_size()),dim.depth());
        auto& mask_buffer = mask_mat->data_buf;

        const float* fa0_ptr = nullptr;
        if(mat_reader.read("fa0",fa0_ptr) ||    // create mask from fib's fa map
           mat_reader.read("image0",fa0_ptr))  // create mask from src's b0
        {
            for(size_t i = 0,sz = dim.size();i < sz;++i)
                if(fa0_ptr[i] > 0.0f)
                    mask_buffer[i] = 1;
        }
        mask_ptr = mask_buffer.data();
        mat_reader.push_back(mask_mat);
        tipl::out() << "mask created from the images";
    }
    if(mask_ptr)
    {
        mat_reader.si2vi = tipl::get_sparse_index(tipl::make_image(mask_ptr,dim));
        mat_reader.mask_cols = dim.plane_size();
        mat_reader.mask_rows = dim.depth();
        tipl::out() << "mask voxels: " << mat_reader.si2vi.size();
    }
    return tipl::make_image(mask_ptr,mask_ptr ? dim : tipl::shape<3>(0,0,0));
}
bool fib_data::load_from_mat(void)
{
    if(!check_fib_dim_vs(mat_reader,dim,vs,trans_to_mni,
                         is_mni = tipl::contains(std::filesystem::path(fib_file_name).filename().string(),".qsdr.")))
        return error_msg = mat_reader.error_msg,false;
    mask = handle_mask(mat_reader);
    if(mask.empty())
        return error_msg = "invalid fib file: cannot create mask",false;
    mat_reader.read("report",report);
    mat_reader.read("steps",steps);
    mat_reader.read("intro",intro);
    mat_reader.read("other_images",other_images);

    if(!dir.add_data(*this))
        return error_msg = dir.error_msg,false;


    is_histology = (dim[2] == 2 && dim[0] > 512 && dim[1] > 512);

    if(!db.load_db_from_fib(this))
        return false;


    if(is_mni)
    {
        // matching templates
        matched_template_id = 0;

        std::string template_name;
        if(mat_reader.read("template",template_name))
        {
            tipl::out() << "template: " << template_name;
            for(size_t index = 0;index < template_name_list.size();++index)
            {
                if(template_name == template_name_list[index])
                {
                    matched_template_id = index;
                    set_template_id(matched_template_id);
                    return true;
                }
            }
        }

        for(int index = template_name_list.size()-1;index >= 0;--index)
            if(tipl::contains(std::filesystem::path(fib_file_name).filename().string(),template_name_list[index]))
            {
                matched_template_id = index;
                tipl::out() << "matched template (by file name): " << template_name_list[index];
                set_template_id(matched_template_id);
                return true;
            }

        for(size_t index = 0;index < template_name_list.size();++index)
        {
            tipl::vector<3> Itvs;
            tipl::shape<3> Itdim;
            if((tipl::io::gz_nifti(qa_template_list[index],std::ios::in) >> Itdim >> Itvs) &&
                std::abs(dim[0]-Itdim[0]*Itvs[0]/vs[0]) < 4.0f)
            {
                matched_template_id = index;
                tipl::out() << "matched template (by image size): " << template_name_list[index];
                set_template_id(matched_template_id);
                return true;
            }
        }
        tipl::out() << "no matched template, use default: " << template_name_list[matched_template_id];
        set_template_id(matched_template_id);
        return true;
    }


    match_template();
    return true;
}

extern int fib_ver,fixel_ver,src_ver,map_ver;
bool save_fz(tipl::io::gz_mat_read& mat_reader,
              tipl::io::gz_mat_write& matfile,
              const std::vector<std::string>& skip_list,
              const std::vector<std::string>& skip_head_list)
{
    tipl::progress prog("saving");
    if(mat_reader.has("mask"))
    {
        tipl::out() << "enabled masked format";
        handle_mask(mat_reader);
        matfile.apply_slope = true;
        matfile.apply_mask = true;
        matfile.mask_rows = mat_reader.mask_rows;
        matfile.mask_cols = mat_reader.mask_cols;
        matfile.si2vi = mat_reader.si2vi;
    }

    if(mat_reader.has("arg"))
        matfile.write("version",map_ver);
    else
        if(mat_reader.has("fa0"))
            matfile.write("version",mat_reader.has("fixel0") ? fixel_ver : fib_ver);
        else
        if(mat_reader.has("b_table"))
            matfile.write("version",src_ver);


    const std::unordered_set<std::string> skip_set(skip_list.begin(), skip_list.end());
    for(unsigned int index = 0;prog(index,mat_reader.size());++index)
    {
        if(!matfile)
            return mat_reader.error_msg = "cannot write to file. please check write permission.",false;
        const auto& name = mat_reader[index].name;
        if(name == "version" || skip_set.count(name) > 0 ||
           std::find_if(skip_head_list.begin(), skip_head_list.end(),[&name](const auto& each) { return name.find(each) == 0; }) != skip_head_list.end())
        {
            tipl::out() << "skip " << name;
            continue;
        }
        mat_reader.flush(index);

        // apply mask
        if(mat_reader[index].size() == matfile.mask_cols*matfile.mask_rows && mat_reader[index].name != "mask")
        {
            tipl::out() << "convert " << name << " data into masked format";
            if(mat_reader[index].is_type<float>())
                matfile.write<tipl::io::masked_sloped>(name,mat_reader.read_as_type<float>(index),
                                                       matfile.mask_rows,matfile.mask_cols);
            else
            if(mat_reader[index].is_type<short>()) // index no slope
                matfile.write<tipl::io::masked>(name,mat_reader.read_as_type<short>(index),
                                                matfile.mask_rows,matfile.mask_cols);
            else
            if(mat_reader[index].is_type<unsigned short>()) // fixel no slope
                matfile.write<tipl::io::masked>(name,mat_reader.read_as_type<unsigned short>(index),
                                                matfile.mask_rows,matfile.mask_cols);
            else
            if(mat_reader[index].is_type<char>())
                matfile.write<tipl::io::masked>(name,mat_reader.read_as_type<char>(index),
                                                matfile.mask_rows,matfile.mask_cols);
            else
            {
                mat_reader.error_msg = "unspported image type in saving mat matrices: " + std::to_string(mat_reader[index].type);
                return false;
            }
            for(const auto& each : mat_reader[index].sub_data)
                matfile.write(*each.get());
            continue;
        }

        tipl::out() << "store " << name << " as is";
        matfile.write(mat_reader[index]);
    }
    return !prog.aborted();
}
bool modify_fib(tipl::io::gz_mat_read& mat_reader,
                const std::string& cmd,
                const std::string& param)
{
    // get all data in delayed read condition
    {
        tipl::progress prog("reading data");
        for(size_t i = 0;prog(i,mat_reader.size());++i)
        {
            auto& mat = mat_reader[i];
            if(mat.has_delay_read() && !mat.read(*(mat_reader.in.get())))
                return false;
        }
        if(prog.aborted())
            return false;
        if(mat_reader.has("mask"))
            handle_mask(mat_reader);
    }
    tipl::out() << "run " << cmd << "," << param;
    if(tipl::begins_with(cmd,"mat_"))
    {
        size_t pos = param.find(' ');
        int row = mat_reader.index_of(param.substr(0,pos));
        if(row >= mat_reader.size())
            return mat_reader.error_msg = "cannot find data field: " + param.substr(0,pos),false;
        if(cmd == "mat_remove")
            return mat_reader.remove(row),true;

        auto value = (pos == std::string::npos ? std::string() : param.substr(pos+1));
        if(value.empty())
            return mat_reader.error_msg = "please assign value",false;

        if(cmd == "mat_resize")
        {
            unsigned int r(0),c(0);
            std::istringstream(value) >> r >> c;
            if(r && c)
                return mat_reader[row].set_row_col(r,c),true;
            return mat_reader.error_msg = "invalid size: " + value,false;
        }

        if(cmd == "mat_set_name")
            return mat_reader[row].set_name(value),true;

        if(cmd == "mat_add_string")
            return mat_reader.insert<char>(row,value),true;
        if(cmd == "mat_add_float")
            return mat_reader.insert<float>(row,value),true;
        if(cmd == "mat_add_int")
            return mat_reader.insert<unsigned int>(row,value),true;
        if(cmd == "mat_add_short")
            return mat_reader.insert<unsigned short>(row,value),true;
        if(cmd == "mat_add_int64")
            return mat_reader.insert<uint64_t>(row,value),true;
        if(cmd == "mat_set_value")
        {
            auto set_value = [&](auto array)
            {
                std::istringstream in(value);
                std::copy(std::istream_iterator<std::remove_reference_t<decltype(array[0])>>(in),
                          std::istream_iterator<std::remove_reference_t<decltype(array[0])>>(),std::back_inserter(array));
                return mat_reader.write(row,array.data(),1,array.size()),true;
            };
            if(mat_reader[row].is_type<float>())
                return set_value(std::vector<float>());
            if(mat_reader[row].is_type<uint64_t>())
                return set_value(std::vector<uint64_t>());
            if(mat_reader[row].is_type<unsigned int>())
                return set_value(std::vector<unsigned int>());
            if(mat_reader[row].is_type<unsigned short>())
                return set_value(std::vector<unsigned short>());
            if(mat_reader[row].is_type<unsigned char>())
                return mat_reader[row].set_text(value),true;
        }
        return mat_reader.error_msg = "invalid mat command:" + cmd,false;
    }

    if(cmd == "save" || cmd == "save_mini")
    {        
        tipl::io::gz_mat_write matfile(param);
        if(!matfile)
            return mat_reader.error_msg = "cannot save file to " + param,false;
        if(tipl::ends_with(param,{".fib.gz",".src.gz"}))
            return mat_reader.error_msg = "cannot save file to fib.gz format",false;

        if(mat_reader.has("dimension") && (mat_reader.has("fa0") || mat_reader.has("image0")))
            handle_mask(mat_reader);

        if(cmd == "save_mini")
            return save_fz(mat_reader,matfile,{"odf_faces","odf_vertices","z0","mapping","dti_fa","md","ad","rd","fa3","fa4","rdi","index3","index4","fixel3","fixel4"},{"nrdi","subject"});
        if(tipl::ends_with(param,".fz"))
            return save_fz(mat_reader,matfile,{"odf_faces","odf_vertices","z0","mapping"},{"subject"});
        return save_fz(mat_reader,matfile,{},{});
    }

    tipl::shape<3> dim,new_dim;
    tipl::vector<3> vs,new_vs;
    tipl::matrix<4,4,float> trans((tipl::identity_matrix())),new_trans;
    bool is_mni;
    if(!check_fib_dim_vs(mat_reader,dim,vs,trans,is_mni))
        return false;

    bool is_fz = mat_reader.has("fa0");

    tipl::progress prog(cmd);
    size_t p = 0;
    bool failed = false;


    tipl::par_for(mat_reader.size(),[&](unsigned int i)
    {
        if(!prog(p++,mat_reader.size()) || failed)
            return;
        auto& mat = mat_reader[i];
        size_t mat_size = mat_reader.cols(i)*mat_reader.rows(i);
        if(mat_size == 3*dim.size())
        {
            // split all three components before the matrix is resized, then interleave them back
            std::vector<tipl::image<3> > new_image(3,tipl::image<3>(dim));
            mat.convert_to<float>();
            auto ptr = mat.get_data<float>();
            for(size_t j = 0,sz = dim.size();j < sz;++j)
                for(size_t d = 0;d < 3;++d)
                    new_image[d][j] = *(ptr++);
            for(size_t d = 0;d < 3;++d)
                if(!tipl::command<tipl::out,tipl::nearest,tipl::io::gz_nifti>(new_image[d],new_vs = vs,new_trans = trans,is_mni,cmd,param,mat_reader.error_msg)) // fiber directions
                    return mat_reader.error_msg = "cannot perform " + cmd,failed = true,void();
            new_dim = new_image[0].shape();
            mat.set_row_col(3*new_dim.plane_size(),new_dim.depth());
            ptr = mat.get_data<float>();
            for(size_t j = 0,sz = new_dim.size();j < sz;++j)
                for(size_t d = 0;d < 3;++d)
                    *(ptr++) = new_image[d][j];
        }
        if(mat_size == dim.size()) // image volumes, including fa, and fiber index
        {
            variant_image new_image;
            new_image.vs = vs;
            new_image.T = trans;
            new_image.shape = dim;
            new_image.is_label = tipl::begins_with(mat.name,{"index","fixel"}) || mat.name == "mask";
            if(new_image.is_label && tipl::contains(cmd,{"normalize","filter","_value"}))
                return;
            if(!new_image.read_mat_image(i,mat_reader))
                return mat_reader.error_msg = "size mismatch at matrix " + mat.name,failed = true,void();
            tipl::out() << mat_reader[i].name;
            bool ok;
            if(is_fz) // nearest for every fz matrix, so fa, index, and dir of a fiber come from the same source voxel
                new_image.apply([&](auto& I)
                {
                    ok = tipl::command<void,tipl::nearest,tipl::io::gz_nifti>(I,new_image.vs,new_image.T,new_image.is_mni,cmd,param,new_image.error_msg);
                    new_image.shape = I.shape();
                });
            else
                ok = new_image.command(cmd,param);
            if(!ok)
                return mat_reader.error_msg = "cannot perform " + cmd + " : " + new_image.error_msg,failed = true,void();

            new_vs = new_image.vs;
            new_trans = new_image.T;
            new_dim = new_image.shape;
            new_image.write_mat_image(i,mat_reader);
        }

    },1);
    if(failed)
        return false;

    if(new_dim != dim)
        mat_reader.write("dimension",new_dim.data(),1,3);
    if(new_vs != vs)
        mat_reader.write("voxel_size",new_vs.data(),1,3);
    if(new_trans != trans)
        mat_reader.write("trans",new_trans.data(),4,4);

    return !prog.aborted();
}

extern std::vector<std::filesystem::path> fib_template_list;
bool fib_data::load_template_fib(size_t id,float reso)
{
    if(id >= fib_template_list.size())
        return error_msg = "invalid template id " + std::to_string(id),false;
    if(fib_template_list[id].empty())
        return error_msg = "cannot find template files",false;
    tipl::progress prog("opening");

    fib_file_name = fib_template_list[id];
    if (!mat_reader.load_from_file(fib_template_list[id],prog))
        return error_msg = mat_reader.error_msg,false;

    tipl::vector<3> native_vs;
    if(mat_reader.read_pointer("voxel_size",native_vs) && reso != native_vs[0])
    {
        tipl::out() << "load template " << fib_template_list[id] << " at resolution " << reso;
        if(!modify_fib(mat_reader,"regrid",std::to_string(reso)))
            return error_msg = mat_reader.error_msg,false;
    }

    if(!load_from_mat())
        return false;
    set_template_id(id);
    return true;
}
bool fib_data::save_to_file(const std::filesystem::path& file_name)
{
    tipl::progress prog("save ",file_name.u8string());
    fib_file_name = file_name;
    tipl::io::gz_mat_write matfile(file_name);
    if(!matfile)
        return error_msg = "cannot save file " + file_name.u8string(),false;

    std::vector<std::string> skip_list({"odf_faces","odf_vertices","z0","mapping",
                                        "report","intro","R2","template","index_name","demo","steps"});
    skip_list.insert(skip_list.end(),db.index_list.begin(),db.index_list.end());
    if(!save_fz(mat_reader,matfile,skip_list,{"subject"}))
        return error_msg = mat_reader.error_msg,false;

    for(unsigned int index = 0;prog(index,db.index_list.size());++index)
        matfile.write<tipl::io::sloped>(db.index_list[index],mat_reader[db.index_list[index]].get_data<float>(),db.subject_names.size(),db.mask_size);

    if(prog.aborted())
        return error_msg = "aborted",false;

    if(db.has_db())
    {
        matfile.write("subject_names",tipl::merge(db.subject_names,'\n'));
        matfile.write("subject_report",db.subject_report);
        matfile.write("index_name",tipl::merge(db.index_list,','));
        matfile.write("demo",db.demo);
        matfile.write("R2",db.R2);
    }
    else
    if(is_mni)
        matfile.write("R2",R2);
    matfile.write("template",template_name_list[template_id]);
    matfile.write("report",report);
    matfile.write("intro",intro);
    db.modified = false;
    return true;
}
void fib_data::remove_slice(size_t index)
{
    mat_reader.remove(slices[index]->name);
    slices.erase(slices.begin()+index);
}

size_t match_volume(tipl::const_pointer_image<3,unsigned char> mask,tipl::vector<3> vs);
void fib_data::match_template(void)
{
    set_template_id(match_volume(mask,vs));
    if(template_id < template_name_list.size())
        tipl::out() << "matched template: " << template_name_list[template_id];
}
float fib_data::default_template_vs(void) const
{
    if(template_id >= template_name_list.size())
        return 1.0f;
    const auto& name = template_name_list[template_id];
    const std::pair<const char*,float> table[] = {
        {"human",2.0f},{"human-neonate",1.25f},{"chimpanzee",1.25f},
        {"rhesus",1.0f},{"marmoset",0.25f},{"rat",0.25f},{"mouse",0.1f}};
    for(const auto& e : table)
        if(name == e.first)
            return e.second;
    return 1.0f;
}

size_t fib_data::get_name_index(const std::string& index_name) const
{
    for(unsigned int index_num = 0;index_num < slices.size();++index_num)
        if(slices[index_num]->name == index_name)
            return index_num;
    for(unsigned int index_num = 0;index_num < slices.size();++index_num)
        if(slices[index_num]->name.find(index_name) != std::string::npos)
            return index_num;
    return slices.size();
}
std::vector<std::string> fib_data::get_index_list() const
{
    std::vector<std::string> index_list;
    for (const auto& each : slices)
        if(!each->optional())
            index_list.push_back(each->name);
    return index_list;
}

bool fib_data::set_dt_index(const std::pair<std::string,std::string>& name_pair,size_t type)
{

    auto find_index = [&](const std::string& metric,size_t& index,std::string& m_name)->bool
    {
        error_msg.clear();
        index = slices.size();
        m_name = metric;
        if(metric == "zero")
            return true;
        if(metric == "one")
            return true;
        index = get_name_index(metric);
        if(index == slices.size())
        {
            error_msg = "cannot find the metric: ";
            error_msg += metric;
            return false;
        }
        if(slices[index]->registering)
        {
            error_msg = "registration undergoing. please wait until registration complete.";
            return false;
        }
        if(slices[index]->name != metric)
            tipl::warning() << "specified " << metric << " but not found. The analysis will use " << (m_name = slices[index]->name);
        return true;
    };

    std::string m1_name,m2_name;
    std::pair<size_t,size_t> pair;
    if(!find_index(name_pair.first,pair.first,m1_name) ||
       !find_index(name_pair.second,pair.second,m2_name))
        return false;

    tipl::image<3> m1(dim),m2(dim);
    if(pair.first < slices.size())
    {
        tipl::out() << " set m1:" << slices[pair.first]->name;
        slices[pair.first]->get_image_in_dwi(m1);
    }
    else
    {
        if(name_pair.first == "one")
        {
            m1 = 1.0f;
            tipl::out() << " set m1: 1";
        }
        else
            tipl::out() << " set m1: 0";
    }

    if(pair.second < slices.size())
    {
        tipl::out() << " set m2:" << slices[pair.second]->name;
        slices[pair.second]->get_image_in_dwi(m2);
    }
    else
    {
        if(name_pair.second == "one")
        {
            m2 = 1.0f;
            tipl::out() << " set m2: 1";
        }
        else
            tipl::out() << " set m2: 0";
    }

    auto& dif = dir.dt_fa_data;
    dif.resize(dim);
    std::fill(dif.begin(),dif.end(),0);
    switch(type)
    {
        case 0: // (m1-m2)÷m1
            dir.dt_metrics = "(" + m1_name + "-" + m2_name + ")/" + m1_name;
            for(size_t k = 0;k < m1.size();++k)
                if(dir.fa[0][k] > 0.0f && m1[k] > 0.0f && m2[k] > 0.0f)
                    dif[k] = 1.0f-m2[k]/m1[k];

        break;
        case 1: // (m1-m2)÷m2
            dir.dt_metrics = "(" + m1_name + "-" + m2_name + ")/" + m2_name;
            for(size_t k = 0;k < m1.size();++k)
                if(dir.fa[0][k] > 0.0f && m1[k] > 0.0f && m2[k] > 0.0f)
                    dif[k] = m1[k]/m2[k]-1.0f;
        break;
        case 2: // m1-m2
            dir.dt_metrics = m1_name + "-" + m2_name;
            for(size_t k = 0;k < m1.size();++k)
                if(dir.fa[0][k] > 0.0f)
                    dif[k] = m1[k]-m2[k];
        break;
        case 3: // (m2-m1)÷m1
            dir.dt_metrics = "(" + m2_name + "-" + m1_name + ")/" + m1_name;
            for(size_t k = 0;k < m1.size();++k)
                if(dir.fa[0][k] > 0.0f && m1[k] > 0.0f && m2[k] > 0.0f)
                    dif[k] = m2[k]/m1[k]-1.0f;

        break;
        case 4: // (m2-m1)÷m2
            dir.dt_metrics = "(" + m2_name + "-" + m1_name + ")/" + m2_name;
            for(size_t k = 0;k < m1.size();++k)
                if(dir.fa[0][k] > 0.0f && m1[k] > 0.0f && m2[k] > 0.0f)
                    dif[k] = 1.0f-m1[k]/m2[k];
        break;
        case 5: // m2-m1
            dir.dt_metrics = m2_name + "-" + m1_name;
            for(size_t k = 0;k < m1.size();++k)
                if(dir.fa[0][k] > 0.0f)
                    dif[k] = m2[k]-m1[k];
        break;
        case 6: // m1/max(m1)
            dir.dt_metrics = m1_name + "/max(" + m1_name + ")";
            {
                float max_v = tipl::max_value(m1);
                if(max_v > 0.0f)
                    for(size_t k = 0;k < m1.size();++k)
                        dif[k] = m1[k]/max_v;
            }
        break;
        case 7: // m2/max(m2)
            dir.dt_metrics = m2_name + "/max(" + m2_name + ")";
            {
                float max_v = tipl::max_value(m2);
                if(max_v > 0.0f)
                    for(size_t k = 0;k < m2.size();++k)
                        dif[k] = m2[k]/max_v;
            }
        break;
    }
    tipl::out() << "dt metrics:" << dir.dt_metrics;
    if(dir.dt_fa.empty())
    {
        dir.dt_fa = std::vector<const float*>(size_t(dir.num_fiber),dif.data());
        // dir.dt_fa can be cleared and re-populated within the same session (a plain run_tracking clears it,
        // switching dt_index1's metric mid-session also clears it) -- don't add a second "dT_metrics" entry
        if(get_name_index("dT_metrics") == slices.size())
            slices.push_back(std::make_shared<slice_model>("dT_metrics",dif.data(),dim));
    }
    return true;
}




void fib_data::get_voxel_info2(int x,int y,int z,std::vector<float>& buf) const
{
    if(!dim.is_valid(x,y,z))
        return;
    size_t space_index = tipl::pixel_index<3>(x,y,z,dim).index();
    if (space_index >= dim.size())
        return;
    for(unsigned int i = 0;i < dir.num_fiber;++i)
        if(dir.fa[i][space_index] == 0.0f)
        {
            buf.push_back(0.0f);
            buf.push_back(0.0f);
            buf.push_back(0.0f);
        }
        else
        {
            auto d = dir.get_fib(space_index,i);
            buf.push_back(d[0]);
            buf.push_back(d[1]);
            buf.push_back(d[2]);
        }
}
void fib_data::get_voxel_information(int x,int y,int z,std::vector<float>& buf) const
{
    if(!dim.is_valid(x,y,z))
        return;
    size_t space_index = tipl::pixel_index<3>(x,y,z,dim).index();
    if (space_index >= dim.size())
        return;
    for(const auto& each : slices)
        if(each->image_ready())
        {
            auto I = each->get_image();
            if(I.empty())
                buf.push_back(0.0f);
            else
                buf.push_back(I.shape() != dim ? I[tipl::vector<3>(x,y,z).to(each->iT)] : I[space_index]);
        }
}

void apply_trans(tipl::vector<3>& pos,const tipl::matrix<4,4>& trans)
{
    if(trans[0] != 1.0f)
        pos[0] *= trans[0];
    if(trans[5] != 1.0f)
        pos[1] *= trans[5];
    if(trans[10] != 1.0f)
        pos[2] *= trans[10];
    pos[0] += trans[3];
    pos[1] += trans[7];
    pos[2] += trans[11];
}

void apply_inverse_trans(tipl::vector<3>& pos,const tipl::matrix<4,4>& trans)
{
    pos[0] -= trans[3];
    pos[1] -= trans[7];
    pos[2] -= trans[11];
    if(trans[0] != 1.0f)
        pos[0] /= trans[0];
    if(trans[5] != 1.0f)
        pos[1] /= trans[5];
    if(trans[10] != 1.0f)
        pos[2] /= trans[10];
}
bool fib_data::add_atlas(const std::filesystem::path& file_name)
{
    if(!std::filesystem::exists(file_name) || !tipl::ends_with(file_name.u8string(),".nii.gz"))
        return false;
    atlas_list.push_back(std::make_shared<atlas>());
    atlas_list.back()->name = file_name.stem().stem().u8string();
    atlas_list.back()->filename = file_name;
    atlas_list.back()->template_to_mni = template_I.empty() ? trans_to_mni : template_to_mni;
    return true;
}
bool fib_data::load_tractography_name_list(void)
{
    if(!tractography_name_list.empty())
        return true;
    auto label_file = tipl::remove_all_suffix(tractography_atlas_file_name) += ".txt";
    std::ifstream in(label_file);
    if(!in)
        return error_msg = "cannot find tractography atlas label text file at " + label_file.u8string(),false;
    tipl::out() << "loading tractography atlas label from " << label_file.u8string();
    std::copy(std::istream_iterator<std::string>(in),std::istream_iterator<std::string>(),std::back_inserter(tractography_name_list));
    return true;
}

void fib_data::set_tractography_atlas(const std::filesystem::path& atlas_file_name)
{
    tractography_atlas_file_name = atlas_file_name;
    tractography_name_list.clear();
    tractography_atlas_roi.reset();
    tractography_atlas_roa.reset();
    track_atlas.reset();
}

void fib_data::set_template_id(size_t new_id)
{
    if(new_id >= template_name_list.size())
        return;
    is_human_data = (template_name_list[new_id] == "human");
    if(new_id != template_id || tractography_atlas_file_name.empty())
    {
        template_id = new_id;
        template_I.clear();
        s2t.clear();
        atlas_list.clear();
        track_atlas.reset();
        has_manual_atlas = false;
        // populate atlas list
        {
            std::string species = tipl::split(std::filesystem::path(t1w_template_list[template_id]).filename().stem().string(),'_')[0];
            std::vector<std::string> atlases;
            for(const auto& entry : std::filesystem::directory_iterator(
                     std::filesystem::path(t1w_template_list[template_id]).parent_path()))
                if(entry.is_regular_file() && tipl::ends_with(entry.path().filename().string(),{".nii",".nii.gz"}) &&
                    !tipl::begins_with(entry.path().filename().string(),species + "_")) // exclude those start with [species]_
                    atlases.push_back(entry.path().string());
            std::sort(atlases.begin(),atlases.end());
            for(auto& each : atlases)
                add_atlas(each);
        }
        // populate other modality name
        t1w_template_file_name = t1w_template_list[template_id];
        t2w_template_file_name = t2w_template_list[template_id];
        wm_template_file_name = wm_template_list[template_id];
        set_tractography_atlas(tract_template_list[template_id]);


        alternative_mapping_index = 0;
        alternative_mapping = { "" };
        //auto files = tipl::search_files(std::filesystem::path(qa_template_list[template_id]).parent_path().string(),"*.mz");
        //alternative_mapping.insert(alternative_mapping.end(),files.begin(),files.end());
    }
}
std::vector<std::string> fib_data::get_tractography_all_levels(void)
{
    load_tractography_name_list();
    std::vector<std::string> list;
    std::string last_insert;
    for(size_t index = 0;index < tractography_name_list.size();++index)
    {
        auto sep_count = std::count(tractography_name_list[index].begin(),tractography_name_list[index].end(),'_');
        if(sep_count >= 2) // sub-bundles
        {
            // get their parent bundle
            auto insert = tractography_name_list[index].substr(0,tractography_name_list[index].find_last_of('_'));
            if(insert != last_insert)
                list.push_back((last_insert = insert));
        }
        list.push_back(tractography_name_list[index]);
    }
    return list;
}
std::vector<std::string> fib_data::get_tractography_level0(void)
{
    std::vector<std::string> list;
    for (const auto &each : tractography_name_list)
    {
        auto level0 = each.substr(0, each.find("_"));
        if(list.empty() || level0 != list.back())
            list.push_back(level0);
    }
    return list;
}
std::vector<std::string> fib_data::get_tractography_level1(const std::string& group)
{
    std::vector<std::string> list;
    std::string last;
    for (const auto &each : tractography_name_list)
    {
        auto sep = tipl::split(each,'_');
        if(sep.size() >= 2 && group == sep[0] && last != sep[1])
        {
            list.push_back(sep[1]);
            last = sep[1];
        }
    }
    return list;
}
std::vector<std::string> fib_data::get_tractography_level2(const std::string& group1,const std::string& group2)
{
    std::vector<std::string> list;
    std::string last;
    for (const auto &each : tractography_name_list)
    {
        auto sep = tipl::split(each,'_');
        if(sep.size() >= 3 && group1 == sep[0] && group2 == sep[1] && last != sep[2])
        {
            list.push_back(sep[2]);
            last = sep[2];
        }
    }
    return list;
}

bool fib_data::load_template(void)
{
    if(!template_I.empty())
        return true;
    if(is_mni && template_id == matched_template_id)
    {
        template_I.resize(dim); // this will skip the load_template function
        template_vs = vs;
        template_to_mni = trans_to_mni;
        return true;
    }
    if(!(tipl::io::gz_nifti(qa_template_list[template_id],std::ios::in) >>
         template_I >> template_vs >> template_to_mni
          >> [&](const std::string& e){tipl::error() << e;error_msg = "cannot load " + qa_template_list[template_id].u8string();}))
        return false;

    float ratio = float(template_I.width()*template_vs[0])/float(dim[0]*vs[0]);
    if(ratio < 0.25f || ratio > 8.0f)
    {
        template_I.clear();
        return error_msg = "image resolution mismatch: ratio=" + std::to_string(ratio),false;
    }

    unsigned int downsampling = 0;
    while((!is_human_data && template_I.width()/3 > int(dim[0])) ||
          (is_human_data && template_vs[0]*2.0f <= int(vs[0])))
    {
        tipl::out() << "downsampling template by 2x to match subject resolution" << std::endl;
        template_vs *= 2.0f;
        template_to_mni[0] *= 2.0f;
        template_to_mni[5] *= 2.0f;
        template_to_mni[10] *= 2.0f;
        tipl::downsampling(template_I);
        ++downsampling;
    }

    for(size_t i = 0;i < atlas_list.size();++i)
        atlas_list[i]->set_template_to_mni(template_to_mni);
    if(tractography_atlas_roi.get())
        tractography_atlas_roi->set_template_to_mni(template_to_mni);
    if(tractography_atlas_roa.get())
        tractography_atlas_roa->set_template_to_mni(template_to_mni);

    // load iso template if exists
    {
        if(!iso_template_list[template_id].empty() &&
           tipl::io::gz_nifti(iso_template_list[template_id],std::ios::in) >> template_I2)
            for(unsigned int i = 0;i < downsampling;++i)
                tipl::downsampling(template_I2);
    }
    template_I *= 1.0f/float(tipl::mean(template_I));
    if(!template_I2.empty())
        template_I2 *= 1.0f/float(tipl::mean(template_I2));

    return true;
}
bool fib_data::get_template_mask(const tipl::shape<3>& target_dim,
                                 const tipl::matrix<4,4>& to_dif,tipl::image<3,unsigned char>& mask_)
{
    if(!map_to_mni())
        return false;
    const auto& s2t = get_sub2temp_mapping();
    if(s2t.empty())
        return error_msg = "no spatial mapping found for warping MNI images",false;

    tipl::image<3> maskT;
    tipl::matrix<4,4> mask_to_mni;
    if(!(tipl::io::gz_nifti(iso_template_list[template_id],std::ios::in) >> mask_to_mni >> maskT))
        return error_msg = "current template does not have a built-in mask",false;

    mask_.resize(target_dim);
    auto to_mask = tipl::from_space(template_to_mni).to(mask_to_mni);
    tipl::out() << "warping template-space slices to the subject space.";
    tipl::par_for(target_dim,[&](const auto& pos)
    {
        mask_[pos.index()] = maskT[s2t[tipl::v(pos).to(to_dif)].to(to_mask)] > 0.0f ? 1:0;
    });
    tipl::morphology::defragment(mask_);
    return true;
}
void fib_data::temp2sub(std::vector<std::vector<float> >&tracts) const
{
    tipl::par_for(tracts.size(),[&](size_t i)
    {
        auto& each = tracts[i];
        if(each.size() < 6)
            return;
        {
            auto beg = each.begin();
            auto end = each.end();
            for(;beg != end;beg += 3)
            {
                tipl::vector<3> p(beg);
                temp2sub(p);
                beg[0] = p[0];
                beg[1] = p[1];
                beg[2] = p[2];
            }
        }

        // modification 2025/08/08: trim invalid points to solve no result problem in cropped volume
        auto first = each.begin();
        while (first + 2 < each.end() && !dim.is_valid(*first, *(first + 1), *(first + 2)))
            first += 3;

        if (first >= each.end())
        {
            each.clear();
            return;
        }

        auto last = each.end() - 3;
        while (last > first && !dim.is_valid(*last, *(last + 1), *(last + 2)))
            last -= 3;

        // Move the valid segment to the beginning of the vector
        size_t new_size = (last - first) + 3;
        std::move(first, last + 3, each.begin());

        each.resize(new_size);
    });
}
bool fib_data::load_track_atlas(bool symmetric)
{
    if(!std::filesystem::exists(tractography_atlas_file_name))
    {
        if(tractography_atlas_file_name.empty())
            error_msg = "no tractography atlas for " + template_name_list[template_id] + " template";
        else
            error_msg = "cannot find atlas file at " + tractography_atlas_file_name.u8string();
        return false;
    }
    if(!load_tractography_name_list())
        return false;

    auto tractography_atlas_roi_file_name = (tipl::remove_all_suffix(tractography_atlas_file_name) += "_roi.nii.gz");
    auto tractography_atlas_roa_file_name = (tipl::remove_all_suffix(tractography_atlas_file_name) += "_roa.nii.gz");


    if(!tractography_atlas_roi.get() && std::filesystem::exists(tractography_atlas_roi_file_name))
    {
        tractography_atlas_roi = std::make_shared<atlas>();
        tractography_atlas_roi->name = "tractography atlas ROI";
        tractography_atlas_roi->filename = tractography_atlas_roi_file_name;
        tractography_atlas_roi->template_to_mni = template_I.empty() ? trans_to_mni : template_to_mni;
    }
    if(!tractography_atlas_roa.get() && std::filesystem::exists(tractography_atlas_roa_file_name))
    {
        tractography_atlas_roa = std::make_shared<atlas>();
        tractography_atlas_roa->name = "tractography atlas ROA";
        tractography_atlas_roa->filename = tractography_atlas_roa_file_name;
        tractography_atlas_roa->template_to_mni = template_I.empty() ? trans_to_mni : template_to_mni;
    }

    if(track_atlas_symmetric != symmetric)
        track_atlas.reset();

    if(!track_atlas.get())
    {
        tipl::progress prog(symmetric ?  "loading symmetric tractography atlas" : "loading asymmetric tractography atlas");
        if(!map_to_mni(tipl::show_prog))
            return false;
        // load the tract to the template space
        auto new_track_atlas = std::make_shared<TractModel>(template_I.shape(),template_vs,template_to_mni);
        new_track_atlas->is_mni = true;
        if(!new_track_atlas->load_tracts_from_file(tractography_atlas_file_name.u8string(),this,true))
        {
            error_msg = "failed to load tractography atlas: " + tractography_atlas_file_name.u8string();
            return false;
        }
        const auto& tracts = new_track_atlas->get_tracts();
        auto& cluster = new_track_atlas->tract_cluster;
        if(cluster.size() != tracts.size() ||
           std::any_of(cluster.begin(),cluster.end(),[&](auto c){return c >= tractography_name_list.size();}))
            return error_msg = "invalid tractography atlas cluster information",false;


        // find left right pairs
        std::vector<unsigned int> pair(tractography_name_list.size(),uint32_t(tractography_name_list.size()));
        for(unsigned int i = 0;i < tractography_name_list.size();++i)
            for(unsigned int j = i + 1;j < tractography_name_list.size();++j)
                if(tractography_name_list[i].size() == tractography_name_list[j].size() &&
                   tractography_name_list[i].back() == 'L' && tractography_name_list[j].back() == 'R' &&
                   tractography_name_list[i].substr(0,tractography_name_list[i].length()-1) ==
                   tractography_name_list[j].substr(0,tractography_name_list[j].length()-1))
                {
                    pair[i] = j;
                    pair[j] = i;
                }

        // copy tract from one side to another
        std::vector<std::vector<float> > new_tracts;
        std::vector<unsigned int> new_cluster;

        if(symmetric)
        {
            for(size_t i = 0;i < tracts.size();++i)
                if(pair[cluster[i]] < tractography_name_list.size())
                {
                    new_tracts.push_back(tracts[i]);
                    auto& tract = new_tracts.back();
                    // mirror in the x
                    for(size_t pos = 0;pos < tract.size();pos += 3)
                        tract[pos] = (template_I.shape()[0]-1)-tract[pos];
                    new_cluster.push_back(pair[cluster[i]]);
                }
        }
        else
        {
            new_tracts = tracts;
            new_cluster = cluster;
        }

        // add adds
        new_track_atlas->add_tracts(new_tracts);
        cluster.insert(cluster.end(),new_cluster.begin(),new_cluster.end());


        // get distance scaling
        auto& s2t = get_sub2temp_mapping();
        if(s2t.empty())
            return false;
        tract_atlas_jacobian = float((s2t[0]-s2t[1]).length());
        // warp tractography atlas to subject space
        {
            tipl::progress prog("warping template tracts to subject space");
            temp2sub(new_track_atlas->get_tracts());
            new_track_atlas->geo = dim;
            new_track_atlas->vs = vs;
            new_track_atlas->trans_to_mni = trans_to_mni;
            new_track_atlas->is_mni = is_mni;
        }

        auto& tract_data = new_track_atlas->get_tracts();
        // get min max length
        {
            std::vector<float> all_lengths(tract_data.size(), 0.0f);

            tipl::par_for(tract_data.size(),[&](size_t i)
            {
                if(tract_data[i].size() < 6)
                    return;
                if(cluster[i] < tractography_name_list.size())
                    all_lengths[i] = float(new_track_atlas->get_tract_length_in_mm(i));
            });

            std::vector<std::vector<float>> cluster_lengths(tractography_name_list.size());

            for(size_t i = 0; i < tract_data.size(); ++i)
                if(cluster[i] < tractography_name_list.size() && all_lengths[i] > 0.0f)
                    cluster_lengths[cluster[i]].push_back(all_lengths[i]);

            std::vector<float> min_length(tractography_name_list.size());
            std::vector<float> max_length(tractography_name_list.size());
            std::vector<float> median_length(tractography_name_list.size());

            tipl::par_for(tractography_name_list.size(),[&](size_t c)
            {
                if(cluster_lengths[c].empty())
                    return;
                auto [min_it, max_it] = std::minmax_element(cluster_lengths[c].begin(), cluster_lengths[c].end());
                min_length[c] = *min_it;
                max_length[c] = *max_it;
                median_length[c] = tipl::median(cluster_lengths[c].begin(),cluster_lengths[c].end());
            });

            tract_atlas_min_length.swap(min_length);
            tract_atlas_max_length.swap(max_length);
            tract_atlas_median_length.swap(median_length);
        }
        track_atlas = std::move(new_track_atlas);
        track_atlas_symmetric = symmetric;
    }
    return true;
}
//---------------------------------------------------------------------------
std::vector<size_t> fib_data::get_track_ids(const std::string& tract_name)
{
    std::vector<size_t> track_ids;
    for(size_t i = 0;i < tractography_name_list.size();++i)
        if(tipl::contains_case_insensitive(tractography_name_list[i],tract_name))
        track_ids.push_back(i);
    return track_ids;
}
//---------------------------------------------------------------------------
std::pair<float,float> fib_data::get_track_minmax_length(const std::string& tract_name)
{
    std::pair<float,float> minmax(0.0f,0.0f);
    auto track_ids = get_track_ids(tract_name);
    if(track_ids.empty())
        return std::make_pair(0.0f,0.0f);
    for(size_t i = 0;i < track_ids.size();++i)
    {
        if(i == 0)
        {
            minmax.first = tract_atlas_min_length[track_ids[0]];
            minmax.second= tract_atlas_max_length[track_ids[0]];
        }
        else
        {
            minmax.first  = std::min<float>(minmax.first,tract_atlas_min_length[track_ids[i]]);
            minmax.second = std::max<float>(minmax.second,tract_atlas_max_length[track_ids[i]]);
        }
    }
    return minmax;
}
//---------------------------------------------------------------------------
float fib_data::get_track_median_length(const std::string& tract_name)
{
    auto track_ids = get_track_ids(tract_name);
    if(track_ids.empty())
        return 0.0f;
    std::vector<float> m;
    for(size_t i = 0;i < track_ids.size();++i)
        m.push_back(tract_atlas_median_length[track_ids[i]]);
    return tipl::median(m.begin(),m.end());
}
//---------------------------------------------------------------------------
template<typename T,typename U>
unsigned int find_nearest_contain(const float* trk,unsigned int length,
                          const T& tract_data,// = track_atlas->get_tracts();
                          const U& tract_cluster)
{
    struct norm1_imp{
        inline float operator()(const float* v1,const float* v2)
        {
            return std::fabs(v1[0]-v2[0])+std::fabs(v1[1]-v2[1])+std::fabs(v1[2]-v2[2]);
        }
    } norm1;

    struct min_min_imp{
        inline float operator()(float min_dis,const float* v1,const float* v2)
        {
            float d1 = std::fabs(v1[0]-v2[0]);
            if(d1 > min_dis)                    return min_dis;
            d1 += std::fabs(v1[1]-v2[1]);
            if(d1 > min_dis)                    return min_dis;
            d1 += std::fabs(v1[2]-v2[2]);
            if(d1 > min_dis)                    return min_dis;
            return d1;
        }
    }min_min;
    size_t best_index = tract_data.size();
    float best_distance = std::numeric_limits<float>::max();
    for(size_t i = 0;i < tract_data.size();++i)
    {
        if(tract_data[i].size() < 6)
            continue;
        bool skip = false;
        float max_dis = 0;
        for(size_t n = 0;n < length;n += 6)
        {
            float min_dis = norm1(&tract_data[i][0],trk+n);
            for(size_t m = 0;m < tract_data[i].size() && min_dis > max_dis;m += 3)
                min_dis = min_min(min_dis,&tract_data[i][m],trk+n);
            if(min_dis > max_dis)
                max_dis = min_dis;
            if(max_dis > best_distance)
            {
                skip = true;
                break;
            }
        }
        if(!skip && max_dis < best_distance)
        {
            best_distance = max_dis;
            best_index = i;
        }
    }
    if(best_index == tract_data.size())
        return std::numeric_limits<unsigned int>::max();
    return tract_cluster[best_index];
}

//---------------------------------------------------------------------------

bool fib_data::recognize(std::shared_ptr<TractModel>& trk,
                         std::vector<unsigned int>& labels,
                         std::vector<unsigned int>& label_count)
{
    if(!load_track_atlas(false/*asymmetric*/))
        return false;
    labels.assign(trk->get_tracts().size(),std::numeric_limits<unsigned int>::max());

    tipl::progress prog("recognizing tracks");
    size_t total = 0;
    tipl::par_for(trk->get_tracts().size(),[&](size_t i)
    {
        if(trk->get_tracts()[i].empty() || prog.aborted())
            return;
        prog(total++,trk->get_tracts().size());
        labels[i] = find_nearest_contain(&(trk->get_tracts()[i][0]),uint32_t(trk->get_tracts()[i].size()),track_atlas->get_tracts(),track_atlas->tract_cluster);
    },tipl::max_thread_count);
    if(prog.aborted())
        return false;
    std::vector<unsigned int> count(tractography_name_list.size());
    for(auto l : labels)
    {
        if(l < count.size())
            ++count[l];
    }
    label_count.swap(count);
    return true;
}

bool fib_data::recognize(std::shared_ptr<TractModel>& trk,
               std::vector<unsigned int>& labels,
               std::vector<std::string> & label_names)
{
    std::vector<unsigned int> c,count;
    if(!recognize(trk,c,count))
        return false;
    std::multimap<unsigned int,unsigned int,std::greater<unsigned int> > tract_list;
    for(unsigned int i = 0;i < count.size();++i)
        if(count[i])
            tract_list.insert(std::make_pair(count[i],i));

    unsigned int index = 0;
    labels.assign(c.size(),std::numeric_limits<unsigned int>::max());
    for(auto p : tract_list)
    {
        for(size_t j = 0;j < c.size();++j)
            if(c[j] == p.second)
                labels[j] = index;
        label_names.push_back(tractography_name_list[p.second]);
        ++index;
    }
    return true;
}

std::multimap<float,std::string,std::greater<float> > fib_data::recognize_and_sort(std::shared_ptr<TractModel> trk)
{
    std::multimap<float,std::string,std::greater<float> > result;
    std::vector<unsigned int> labels,count;
    if(!load_track_atlas(false/*asymmetric*/) || !recognize(trk,labels,count))
        return result;
    auto sum = std::accumulate(count.begin(),count.end(),0);
    for(size_t i = 0;i < count.size();++i)
        if(count[i])
            result.insert(std::make_pair(float(count[i])/float(sum),tractography_name_list[i]));
    return result;
}
void fib_data::recognize_report(std::shared_ptr<TractModel>& trk,std::string& report)
{
    auto result = recognize_and_sort(trk);
    if(result.empty())
        return;
    size_t n = 0;
    std::ostringstream out;
    for(auto& r : result)
    {
        if(r.first < 0.01f) // only report greater than 1%
            break;
        if(n)
            out << (n == result.size()-1 ? (result.size() == 2 ? " and ":", and ") : ", ");
        out <<  r.second;
        ++n;
    }
    report += out.str();
}

bool to_t1wt2w_templates(tipl::reg::mm_reg<tipl::out>& reg,size_t template_id,bool be)
{
    tipl::out() << "reloading all t1w/t2w/iso";
    if(!reg.load_template<tipl::io::gz_nifti>(0,t1w_template_list[template_id]))
        return false;
    reg.match_resolution(true,0.5f,std::numeric_limits<float>::max() /* won't downsize I[0]*/);

    if(!reg.load_template<tipl::io::gz_nifti>(1,t2w_template_list[template_id]) ||
       !reg.load_template<tipl::io::gz_nifti>(2,iso_template_list[template_id]))
        return false;

    if(be)
    {
        reg.modality_names = {"t1w_be","t2w_be","iso"};
        tipl::out() << "using t1w_be/t2w_be/qa/iso for registration..." << std::endl;
        auto& It = reg.It;
        tipl::preserve(It[0].begin(),It[0].end(),It[2].begin());
        tipl::preserve(It[1].begin(),It[1].end(),It[2].begin());
    }
    else
    {
        reg.modality_names = {"t1w","t2w","iso"};
        tipl::out() << "using t1w/t2w/qa/iso for registration..." << std::endl;
    }

    reg.linear_param.cost_type = tipl::reg::mutual_info;
    reg.linear_reg(tipl::prog_aborted);
    if(tipl::prog_aborted)
        return true;
    auto best_index = std::max_element(reg.r.begin(),reg.r.end())-reg.r.begin();
    auto best_m = reg.modality_names[best_index];


    reg.It[0] = reg.It[best_index];
    reg.It[1].clear();
    reg.linear_param.cost_type = tipl::reg::corr;
    reg.modality_names = {best_m};
    tipl::out() << "using " << best_m << " for registration";
    return true;
}
std::filesystem::path fib_data::get_mapping_file_name(void) const
{
    std::filesystem::path output_file_name = fib_file_name;
    output_file_name += "." + template_name_list[template_id];
    if(alternative_mapping_index)
        output_file_name += std::to_string(alternative_mapping_index);
    output_file_name += ".mz";
    return output_file_name;
}

bool save_warping(const tipl::reg::mm_reg<tipl::out>& reg,const std::filesystem::path& filename);
bool load_warping(tipl::reg::mm_reg<tipl::out>& reg,const std::filesystem::path& filename);
template<typename reg_type>
bool load_alternative_warping(reg_type& reg,const std::filesystem::path& filename)
{
    reg_type alt_reg;
    tipl::out() << "open alternative warping " << filename;
    if(!load_warping(alt_reg,filename) ||
        alt_reg.Is != alt_reg.Its ||
        alt_reg.IR != alt_reg.ItR ||
        alt_reg.arg != tipl::affine_param<float,3>())
    {
        reg.error_msg = "invalid alternative mapping";
        return false;
    }
    alt_reg.to_space(reg.Its,reg.ItR);
    for(auto& each : reg.modality_names)
        each = "alt-"+each;
    reg.previous_f2t.swap(alt_reg.t2f_dis);
    reg.previous_t2f.swap(alt_reg.f2t_dis);
    reg.previous_It.resize(reg.It.size());
    for(size_t i = 0;i < reg.It.size() && !reg.It[i].empty();++i)
    {
        reg.previous_It[i] = alt_reg.template apply_warping<true,tipl::interpolation::cubic>(reg.It[i]);
        reg.previous_It[i].swap(reg.It[i]);
    }
    return true;
}

bool fib_data::map_to_mni(bool background)
{
    if(!load_template())
        return false;
    if(is_mni && template_id == matched_template_id)
        return true;
    if(mapping_running)
        return error_msg = "normalization is running in the background (step "+std::to_string(prog)+" of 4); try again when it finishes",false;
    if(!s2t.empty() && !t2s.empty())
        return true;
    auto output_file_name = get_mapping_file_name();
    if(std::filesystem::exists(output_file_name))
    {
        tipl::out() << "use existing mapping";
        tipl::progress p("open ",output_file_name.u8string());
        if(load_mapping(output_file_name))
            return true;
        if(!error_msg.empty())
        {
            tipl::out() << "cannot use existing mapping file: " << error_msg;
            error_msg.clear();
        }
    }

    auto lambda = [this,output_file_name]()
    {
        std::atomic<bool>& aborted = async_mapping ? mapping_abort.val : tipl::prog_aborted; // a background run must not abort or be aborted by other progress
        prog = 1;
        tipl::reg::mm_reg<tipl::out> reg;
        reg.linear_param.search_count = search_count;

        reg.modality_names = {"qa","iso"};

        size_t iso_index = get_name_index("iso");
        if(slices.size() == iso_index)
            iso_index = get_name_index("rd");

        reg.I[0] = tipl::reg::subject_image_pre(tipl::image<3>(dir.fa[0],dim));
        if(iso_index < slices.size())
            reg.I[1] = tipl::reg::subject_image_pre(tipl::image<3>(slices[iso_index]->get_image()));

        reg.Is = dim;
        reg.Ivs = vs;
        reg.IR = trans_to_mni;

        reg.It[0] = tipl::reg::template_image_pre(template_I);
        reg.It[1] = tipl::reg::template_image_pre(template_I2);

        reg.Its = template_I.shape();
        reg.Itvs = template_vs;
        reg.ItR = template_to_mni;


        // not FIB file, use t1w/t1w or others as template
        if(mask.empty())
        {
            if(!to_t1wt2w_templates(reg,template_id,is_be))
                return error_msg = "cannot perform normalization",aborted = true,void();
        }
        else
            reg.match_resolution(false);


        prog = 2;
        if(has_manual_atlas)
        {
            reg.arg = manual_template_T;
            reg.calculate_linear_r();
        }
        else
        {
            if(alternative_mapping_index && alternative_mapping_index < alternative_mapping.size() &&
              !load_alternative_warping(reg,alternative_mapping[alternative_mapping_index]))
            {
                error_msg = reg.error_msg;
                aborted = true;
                return;
            }
            reg.linear_reg(aborted);
        }
        if(aborted)
            return;
        prog = 3;

        if(!reg.nonlinear_reg(aborted))
        {
            error_msg = reg.error_msg;
            aborted = true;
            return;
        }
        if((R2 = tipl::max_value(reg.r)) < 0.3f)
        {
            error_msg = "poor registration result.";
            aborted = true;
        }
        if(aborted)
            return;

        reg.to_It_space(template_I.shape(),template_to_mni);
        reg.to_I_space(dim,trans_to_mni);

        s2t.swap(reg.from2to);
        t2s.swap(reg.to2from);

        prog = 4;
        if(!save_warping(reg,output_file_name))
            tipl::error() << reg.error_msg;
    };

    error_msg.clear();
    prog = 0;
    if(async_mapping) // the caller tells the user and returns; the tracking window status bar shows the progress
    {
        mapping_abort = false;
        mapping_running = true;
        reg_threads.push_back(std::make_shared<std::thread>([this,lambda]{lambda();mapping_running = false;}));
        return error_msg = "normalization started in the background; try again when it finishes",false;
    }
    tipl::progress p("normalization");
    if(background)
    {
        reg_threads.push_back(std::make_shared<std::thread>(lambda));
        while(p(prog,4))
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        if(p.aborted())
        {
            if(error_msg.empty())
                error_msg = "aborted.";
            prog = 0;
        }
        return !p.aborted();
    }
    lambda();
    return !p.aborted();
}
bool fib_data::load_mapping(const std::filesystem::path& file_name)
{
    if(tipl::ends_with(file_name.u8string(),".mz"))
    {
        if(std::filesystem::last_write_time(file_name) < std::filesystem::last_write_time(fib_file_name))
        {
            error_msg = "The mapping file was created before the fib file.";
            return false;
        }
        tipl::reg::mm_reg<tipl::out> map;
        if(!load_warping(map,file_name))
        {
            error_msg = map.error_msg;
            return false;
        }
        if(map.from2to.shape() != dim)
        {
            error_msg = "image size mismatch in the mapping file";
            return false;
        }
        if(map.to2from.shape() != template_I.shape() || map.ItR != template_to_mni)
        {
            tipl::out() << "transform mappings";
            tipl::out() << "dim: " << map.to2from.shape() << "->" << template_I.shape();
            tipl::out() << "trans: " << map.ItR;
            tipl::out() << "new trans:" << template_to_mni;
            map.to_It_space(template_I.shape(),template_to_mni);
        }

        s2t.swap(map.from2to);
        t2s.swap(map.to2from);

        prog = 6;
        return true;
    }

    return error_msg = "unsupported mapping format",false;
}

void fib_data::temp2sub(tipl::vector<3>& pos) const
{
    if((is_mni && template_id == matched_template_id) || t2s.empty())
        return;
    if(pos[2] < 0.0f)
        pos[2] = 0.0f;
    pos = t2s[pos];
}

void fib_data::sub2temp(tipl::vector<3>& pos)
{
    if(is_mni && template_id == matched_template_id || s2t.empty())
        return;
    if(pos[2] < 0.0f)
        pos[2] = 0.0f;
    pos = s2t[pos];
}
void fib_data::sub2mni(tipl::vector<3>& pos)
{
    sub2temp(pos);
    apply_trans(pos,template_to_mni);
}
void fib_data::mni2sub(tipl::vector<3>& pos)
{
    apply_inverse_trans(pos,template_to_mni);
    temp2sub(pos);
}
std::shared_ptr<atlas> fib_data::get_atlas(const std::string& atlas_name)
{
    for(auto at : atlas_list)
        if(at->name == atlas_name)
            return at;
    if(!add_atlas(atlas_name))
    {
        error_msg = atlas_name + " is not one of the built-in atlases or an readable nifti file";
        return std::shared_ptr<atlas>();
    }
    return atlas_list.back();
}

bool fib_data::get_atlas_roi(const std::string& atlas_name,const std::string& region_name,std::vector<tipl::vector<3,short> >& points)
{
    auto at = get_atlas(atlas_name);
    if(!at.get())
        return error_msg = "cannot find atlas: "+atlas_name,false;
    return get_atlas_roi(at,region_name,points);
}
bool fib_data::get_atlas_roi(std::shared_ptr<atlas> at,const std::string& region_name,std::vector<tipl::vector<3,short> >& points)
{
    if(!at.get())
        return false;
    auto roi_index = uint32_t(std::find(at->get_list().begin(),at->get_list().end(),region_name)-at->get_list().begin());
    if(roi_index == at->get_list().size())
    {
        bool ok = false;
        roi_index = uint32_t(QString(region_name.c_str()).toInt(&ok));
        if(!ok)
        {
            error_msg = "cannot find region: ";
            error_msg += region_name;
            return false;
        }
    }
    return get_atlas_roi(at,roi_index,points);
}
bool fib_data::get_atlas_roi(std::shared_ptr<atlas> at,unsigned int roi_index,
                             const tipl::shape<3>& new_geo,const tipl::matrix<4,4>& to_diffusion_space,
                             std::vector<tipl::vector<3,short> >& points)
{
    if(!at || roi_index >= at->get_list().size())
        return error_msg = "invalid atlas region index",false;
    if(get_sub2temp_mapping().empty() || !at->load_from_file())
    {
        error_msg = "no mni mapping";
        return false;
    }
    tipl::out() << "loading " << at->get_list()[roi_index] << " from " << at->name << std::endl;


    // trigger atlas loading to avoid crash in multi thread
    if(!at->load_from_file())
        return error_msg = "cannot read atlas file " + at->filename.u8string(),false;

    std::vector<std::vector<tipl::vector<3,short> > > buf(tipl::max_thread_count);
    if(new_geo == dim && to_diffusion_space == tipl::identity_matrix())
    {
        tipl::par_for<tipl::dynamic_with_id>(s2t.shape(),[&](const tipl::pixel_index<3>& index,size_t id)
        {
            if (at->is_labeled_as(s2t[index.index()], roi_index))
                buf[id].push_back(tipl::vector<3,short>(index.begin()));
        },tipl::max_thread_count);
    }
    else
    {
        tipl::par_for<tipl::dynamic_with_id>(new_geo,[&](const tipl::pixel_index<3>& index,size_t id)
        {
            tipl::vector<3> p(index),p2;
            p.to(to_diffusion_space);
            if(!tipl::estimate(s2t,p,p2))
                return;
            if (at->is_labeled_as(p2, roi_index))
                buf[id].push_back(tipl::vector<3,short>(index.begin()));
        },tipl::max_thread_count);
    }
    tipl::aggregate_results(std::move(buf),points);
    return true;
}

bool fib_data::get_atlas_all_roi(std::shared_ptr<atlas> at,
                                 const tipl::shape<3>& new_geo,const tipl::matrix<4,4>& to_diffusion_space,
                                 std::vector<std::vector<tipl::vector<3,short> > >& points,
                                 std::vector<std::string>& names)
{
    if(get_sub2temp_mapping().empty())
        return error_msg = "cannot warp subject image to the template space",false;
    // trigger atlas loading to avoid crash in multi thread
    if(!at.get())
        return error_msg = "cannot load atlas",false;
    if(!at->load_from_file())
        return error_msg = "cannot read atlas file " + at->filename.u8string(),false;
    std::vector<std::vector<std::vector<tipl::vector<3,short> > > > region_voxels(tipl::max_thread_count);
    for(auto& region : region_voxels)
    {
        region.clear();
        region.resize(at->get_list().size());
    }

    bool need_trans = (new_geo != dim || to_diffusion_space != tipl::identity_matrix());
    auto shape = need_trans ? new_geo : dim;
    tipl::par_for<tipl::dynamic_with_id>(shape,[&](const tipl::pixel_index<3>& index,size_t id)
    {
        tipl::vector<3> p2;
        if(need_trans)
        {
            tipl::vector<3> p(index);
            p.to(to_diffusion_space);
            if(!tipl::estimate(s2t,p,p2))
                return;
        }
        else
            p2 = s2t[index.index()];

        if(at->is_multiple_roi)
        {
            std::vector<uint16_t> region_indicies;
            at->region_indices_at(p2,region_indicies);
            if(region_indicies.empty())
                return;
            tipl::vector<3,short> point(index.begin());
            for(unsigned int i = 0;i < region_indicies.size();++i)
            {
                auto region_index = region_indicies[i];
                region_voxels[id][region_index].push_back(point);
            }
        }
        else
        {
            int region_index = at->region_index_at(p2);
            if(region_index < 0 || region_index >= int(region_voxels[id].size()))
                return;
            region_voxels[id][uint32_t(region_index)].push_back(tipl::vector<3,short>(index.begin()));
        }
    },tipl::max_thread_count);

    for(size_t i = 0;i < at->get_list().size();++i)
    {
        names.push_back(at->get_list()[i]);
        std::vector<tipl::vector<3,short> > region_points(std::move(region_voxels[0][i]));
        // aggregating results from all threads
        for(size_t j = 1;j < region_voxels.size();++j)
            region_points.insert(region_points.end(),
                    std::make_move_iterator(region_voxels[j][i].begin()),std::make_move_iterator(region_voxels[j][i].end()));
        std::sort(region_points.begin(),region_points.end());
        points.push_back(std::move(region_points));
    }
    return true;
}

const tipl::image<3,tipl::vector<3,float> >& fib_data::get_sub2temp_mapping(void)
{
    if(s2t.empty() &&
       map_to_mni(tipl::show_prog) &&
       is_mni && template_id == matched_template_id)
    {
        s2t.resize(dim);
        tipl::par_for<tipl::sequential>(s2t.shape(),[&](const tipl::pixel_index<3>& index)
        {
            s2t[index.index()] = index.begin();
        });
    }
    return s2t;
}

