#ifndef SliceModelH
#define SliceModelH
#include <atomic>
#include <memory>
#include <future>
#include "zlib.h"
#include "TIPL/tipl.hpp"

// ---------------------------------------------------------------------------
class fib_data;
class slice_model;
class SliceModel {
public:
    std::shared_ptr<fib_data> handle;
    std::shared_ptr<slice_model> view;
    bool is_diffusion_space = true;
    tipl::matrix<4,4> to_dif,to_slice;
    tipl::shape<3> dim;
    tipl::vector<3> vs;
    tipl::matrix<4,4> trans_to_mni;
    template<typename T>
    auto bind(T& I)
    {
        return std::tie(vs,trans_to_mni,I);
    }
    template<typename T>
    auto bind(const T& I) const
    {
        return std::tie(vs,trans_to_mni,I);
    }
public:
    bool is_overlay = false;
    bool stay = false;
    bool directional_color = false;
public:
    // for directx
    tipl::vector<3,int> slice_pos;
    bool slice_visible[3];
public:
    SliceModel(std::shared_ptr<fib_data> new_handle,std::shared_ptr<slice_model> new_view);
    virtual ~SliceModel(void){}
public:
    std::pair<float,float> get_value_range(void) const;
    std::pair<float,float> get_contrast_range(void) const;
    std::pair<unsigned int,unsigned int> get_contrast_color(void) const;
    void set_contrast_range(float min_v,float max_v);
    void set_contrast_color(unsigned int min_c,unsigned int max_c);
    virtual void get_slice(tipl::color_image& image,
                           unsigned char cur_dim,int pos,
                           const std::vector<std::shared_ptr<SliceModel> >& overlay_slices) const;
    virtual void get_high_reso_slice(tipl::color_image& image,unsigned char cur_dim,int pos,
                           const std::vector<std::shared_ptr<SliceModel> >& overlay_slices) const;
    virtual tipl::const_pointer_image<3> get_source(void) const;
    std::string get_name(void) const;
public:
    auto toDiffusionSpace(unsigned char cur_dim,int x,int y) const
    {
        auto v = tipl::slice2space<tipl::vector<3> >(cur_dim, x, y, slice_pos[cur_dim]);
        if(!is_diffusion_space)
        {
            v.to(to_dif);
            v.round();           
        }
        return v;
    }
    auto toOtherSlice(std::shared_ptr<SliceModel> other_slice,
                      unsigned char cur_dim,int x,int y) const
    {
        auto v = tipl::slice2space<tipl::vector<3> >(cur_dim, x, y, slice_pos[cur_dim]);
        if(!is_diffusion_space)
            v.to(to_dif);
        if(!other_slice->is_diffusion_space)
            v.to(other_slice->to_slice);
        return v;
    }
    template<typename U,typename V>
    auto to3DSpace(unsigned char cur_dim,V x, V y) const
    {
        return tipl::slice2space<U>(cur_dim, x, y, slice_pos[cur_dim]);
    }
public:

    void get_other_slice_pos(unsigned char cur_dim,int& x, int& y) const {
            x = slice_pos[(cur_dim + 1) % 3];
            y = slice_pos[(cur_dim + 2) % 3];
            if (cur_dim == 1)
                    std::swap(x, y);
    }
    bool set_slice_pos(int x,int y,int z)
    {
        if(!dim.is_valid(x,y,z))
            return false;
        bool has_updated = false;
        if(slice_pos[0] != x)
        {
            slice_pos[0] = x;
            has_updated = true;
        }
        if(slice_pos[1] != y)
        {
            slice_pos[1] = y;
            has_updated = true;
        }
        if(slice_pos[2] != z)
        {
            slice_pos[2] = z;
            has_updated = true;
        }
        return has_updated;
    }
    void get_slice_positions(unsigned int cur_dim,std::vector<tipl::vector<3,float> >& points)
    {
        points.resize(4);
        tipl::get_slice_positions(cur_dim, slice_pos[cur_dim],dim,points);
        if(!is_diffusion_space)
            for(auto& p : points)
                p.to(to_dif);
    }
    void apply_overlay(tipl::color_image& show_image,
                       unsigned char dim,
                       std::shared_ptr<SliceModel> other_slice,
                       float zoom = 1.0f) const;
};

class CustomSliceModel : public SliceModel {
public:
    std::filesystem::path source_file_name;
    std::string error_msg = "unknown error";
    std::vector<std::filesystem::path> source_files;
public:
    std::shared_ptr<std::thread> thread;
    tipl::affine_param<float> arg_min;
    std::atomic<bool> terminated{true};
    std::atomic_bool running = false;
    void terminate(void);
    void wait(void);
    void argmin(void);
    void run_registration(void);
    void update_transform(void);
public:
    CustomSliceModel(std::shared_ptr<fib_data> new_handle,const std::filesystem::path& source_file_name_);
    CustomSliceModel(std::shared_ptr<fib_data> new_handle,const std::vector<std::filesystem::path>& file_list);
    CustomSliceModel(std::shared_ptr<fib_data> new_handle,std::shared_ptr<slice_model> new_slice);
    ~CustomSliceModel(void);
    bool save_mapping(const std::filesystem::path& file_name);
    bool load_mapping(const std::filesystem::path& file_name);
public:
    bool is_mni = false;
    tipl::image<3> source_images;
    auto binded_image(void)         {return std::tie(vs,trans_to_mni,is_mni,source_images);}
    auto binded_image(void) const   {return std::tie(vs,trans_to_mni,is_mni,source_images);}
    template<typename T> auto bind(T& I)             {return std::tie(vs,trans_to_mni,is_mni,I);}
    template<typename T> auto bind(const T& I) const {return std::tie(vs,trans_to_mni,is_mni,I);}
    void update_image(tipl::image<3>&& new_image);
    void update_image(void);
public:
    tipl::color_image picture,high_reso_picture;
public:
    tipl::image<2,tipl::vector<2> > warp_field,warp_field_high_reso;
    tipl::color_image picture_warped,high_reso_picture_warped;
    void warp_picture(tipl::vector<2> from,tipl::vector<2> to);
public:
    virtual void get_slice(tipl::color_image& image,
                           unsigned char,int,
                           const std::vector<std::shared_ptr<SliceModel> >& overlay_slices) const;
    virtual void get_high_reso_slice(tipl::color_image& image,unsigned char cur_dim,int pos,
                           const std::vector<std::shared_ptr<SliceModel> >& overlay_slices) const;
    virtual tipl::const_pointer_image<3> get_source(void) const;
public:
    bool load_slices(void);
};

#endif
