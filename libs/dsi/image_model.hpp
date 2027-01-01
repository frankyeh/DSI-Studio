#ifndef IMAGE_MODEL_HPP
#define IMAGE_MODEL_HPP
#include "basic_voxel.hpp"
struct distortion_map{
    const float pi_2 = 3.14159265358979323846f/2.0f;
    tipl::image<3,int> i1,i2;
    tipl::image<3> w1,w2;
    void operator=(const tipl::image<3>& d)
    {
        int n = d.width();
        i1.resize(d.shape());
        i2.resize(d.shape());
        w1.resize(d.shape());
        w2.resize(d.shape());
        int max_n = n-1;
        tipl::par_for(d.height()*d.depth(),[&](int pos)
        {
            pos *= n;
            int* i1p = &i1[0]+pos;
            int* i2p = &i2[0]+pos;
            float* w1p = &w1[0]+pos;
            float* w2p = &w2[0]+pos;
            const float* dp = &*d.begin()+pos;
            for(int i = 0;i < n;++i)
            {
                if(dp[i] == 0.0f)
                {
                    i1p[i] = i;
                    i2p[i] = i;
                    w1p[i] = 0.0f;
                    w2p[i] = 0.0f;
                    continue;
                }
                float p1 = std::max<float>(0.0f,std::min<float>(float(i)+d[i],max_n));
                float p2 = std::max<float>(0.0f,std::min<float>(float(i)-d[i],max_n));
                i1p[i] = int(p1);
                i2p[i] = int(p2);
                w1p[i] = p1-std::floor(p1);
                w2p[i] = p2-std::floor(p2);
            }
        });
    }
    void calculate_displaced(tipl::image<3>& j1,
                             tipl::image<3>& j2,
                             const tipl::image<3>& v)
    {
        int n = v.width();
        j1.clear();
        j2.clear();
        j1.resize(v.shape());
        j2.resize(v.shape());
        tipl::par_for(v.height()*v.depth(),[&](int pos)
        {
            pos *= n;
            const int* i1p = &i1[0]+pos;
            const int* i2p = &i2[0]+pos;
            const float* w1p = &w1[0]+pos;
            const float* w2p = &w2[0]+pos;
            const float* vp = &*v.begin()+pos;
            float* j1p = &j1[0]+pos;
            float* j2p = &j2[0]+pos;
            for(int i = 0;i < n;++i)
            {
                float value = vp[i];
                int i1 = i1p[i];
                int i2 = i2p[i];
                float vw1 = value*w1p[i];
                float vw2 = value*w2p[i];
                j1p[i1] += value-vw1;
                j1p[i1+1] += vw1;
                j2p[i2] += value-vw2;
                j2p[i2+1] += vw2;
            }
        });



    }

    void calculate_original(const tipl::image<3>& v1,
                const tipl::image<3>& v2,
                tipl::image<3>& v)
    {
        int n = v1.width();
        int n2 = n + n;
        int block2 = n*n;
        v.clear();
        v.resize(v1.shape());
        tipl::par_for(v1.height()*v1.depth(),[&](int pos)
        {
            pos *= n;
            const int* i1p = &i1[0]+pos;
            const int* i2p = &i2[0]+pos;
            const float* w1p = &w1[0]+pos;
            const float* w2p = &w2[0]+pos;
            std::vector<float> M(size_t(block2*2)); // a col by col + col matrix
            float* p = &M[0];
            for(int i = 0;i < n;++i,p += n2)
            {
                int i1v = i1p[i];
                int i2v = i2p[i];
                p[i1v] += 1.0f-w1p[i];
                p[i1v+1] += w1p[i];
                p[i2v+n] += 1.0f-w2p[i];
                p[i2v+1+n] += w2p[i];
            }
            std::vector<float> y(n2);
            std::copy_n(v1.data()+pos,n,y.data());
            std::copy_n(v2.data()+pos,n,y.data()+n);
            tipl::mat::pseudo_inverse_solve(&M[0],y.data(),v.data()+pos,tipl::shape<2>(uint32_t(n),uint32_t(n2)));
        });
    }
    void sample_gradient(const tipl::image<3>& g1,
                         const tipl::image<3>& g2,
                         tipl::image<3>& new_g)
    {
        int n = g1.width();
        new_g.clear();
        new_g.resize(g1.shape());
        tipl::par_for(g1.height()*g1.depth(),[&](int pos)
        {
            pos *= n;
            const int* i1p = &i1[0]+pos;
            const int* i2p = &i2[0]+pos;
            const float* w1p = &w1[0]+pos;
            const float* w2p = &w2[0]+pos;
            const float* g1p = &*g1.begin()+pos;
            const float* g2p = &*g2.begin()+pos;
            float* new_gp = &new_g[0]+pos;
            for(int i = 0;i < n;++i)
            {
                int i1 = i1p[i];
                int i2 = i2p[i];
                float w1 = w1p[i];
                float w2 = w2p[i];
                new_gp[i] += g1p[i1]*(1.0f-w1)+g1p[i1+1]*w1;
                new_gp[i] += g2p[i2]*(1.0f-w2)+g2p[i2+1]*w2;
            }
        });
    }
};

class DwiHeader;
class fib_data;
struct tissue_model;
struct src_data
{
    friend struct tissue_model;
    src_data(void){}
    src_data(const src_data&) = delete;
    src_data operator=(const src_data&) = delete;

public:
public:
    Voxel voxel;
    std::filesystem::path file_name,output_file_name;
    mutable std::string error_msg;
    std::string topup_eddy_report;
    bool apply_mask = false;
    bool is_human_data = true;
    auto corrected_file(void) const{return std::filesystem::path(file_name) += ".corrected.nii.gz";}
private:
    auto acqparam_file(void) const{return std::filesystem::path(file_name) += ".topup.acqparams.txt";}
    auto temp_nifti(void)  const{return std::filesystem::path(file_name) += ".nii.gz";}
    auto corrected_output(void) const{return std::filesystem::path(file_name) += ".corrected";}
    auto topup_output(void) const
    {
        auto stem = file_name.stem().u8string();
        std::replace(stem.begin(),stem.end(),'.','_');
        return file_name.parent_path()/stem;
    }
    auto topup_result(void) const {return std::filesystem::path(topup_output()) += "_fieldcoef.nii.gz";}
public:
    std::vector<tipl::vector<3,float> > src_bvectors;
public:
    std::vector<float> src_bvalues;
    std::vector<tipl::image<3> > src_dwi_data;
    tipl::image<3,unsigned char>dwi;
    // max b=4000 -> param=1.25,  optimal param = 1.25*sqrt(4000)/sqrt(max_b)
    float get_optimal_L(void) const {return 80.0f/std::sqrt(tipl::max_value(src_bvalues));}
public:
    void draw_mask(tipl::color_image& buffer,int position);
    void update_dwi_sum(void);
    void update_mask(void);
    void set_template_id(size_t new_id);
    bool warp_b0_to_image(tipl::reg::mm_reg<tipl::out>& r);
    bool warp_to_template(tipl::reg::mm_reg<tipl::out>& r);
    bool mask_from_unet(tipl::image<3> b0 = tipl::image<3>());
    bool mask_from_template(void);
    bool mask_from_bam(void);
    bool check_b_table(bool use_template = true);
    bool load_intro(const std::filesystem::path& file_name);
public:
    std::string get_report(bool dwi_part_only = false);
public:
    std::vector<std::pair<size_t,size_t> > get_bad_slices(void);
    std::pair<float,float> quality_control_neighboring_dwi_corr(void);
    float dwi_contrast(void);
public:

    int long_axis_direction(void) const
    {
        return tipl::long_axis(voxel.mask,voxel.vs);
    }
    int symmetric_axis_direction(void) const
    {
        return tipl::symmetric_axis(voxel.mask,voxel.vs);
    }
    int64_t bottom_top_difference(void);
    int64_t anterior_posterior_difference(void);

public:
    std::vector<size_t> get_sorted_dwi_index(void);
    void flip_b_table(const unsigned char* order);
    bool regenerate_b_table(std::filesystem::path reference_file); // from a reference SRC aligned to this subject; empty: the current template's reference (<template>.sz)
    bool convert_b_table(const std::filesystem::path& target_file); // shell DWI converted to a shell SRC or a scheme, e.g. b1000o4,b2000o5
    bool convert_b_table(std::vector<float> bvalues,std::vector<tipl::vector<3,float> > bvectors,std::vector<tissue_model> target); // converted to the attenuation of each target shell (empty: own, scaled with b)
    void flip_dwi(unsigned char type);
    void rotate_one_dwi(unsigned int dwi_index,const tipl::transformation_matrix<double>& affine);
    void rotate(const tipl::shape<3>& new_geo,
                const tipl::vector<3>& new_vs,
                const tipl::transformation_matrix<double>& affine);
    void resample(const tipl::vector<3>& new_vs);
    void smoothing(void);
    bool scheme_balance(const std::string& scheme);
    bool correct_signal_drift(void);
    bool align_acpc(float reso,const src_data* space = nullptr,const std::vector<tissue_model>* convert = nullptr);
    void crop(tipl::vector<3,int> range_min,tipl::vector<3,int> range_max);
    void trim(size_t border = 0);
public:
    bool correct_distortion_by_t1w(const std::string& t1w_filename,float target_resolution = 0.0f);
    void correction_axis(void);
    bool correct_motion(void);
    bool correct_bias_field(void);
    bool add_other_image(const std::string& name,const std::filesystem::path& filename);
public:
    std::shared_ptr<src_data> rev_pe_src;
    tipl::shape<3> topup_size;
    void setup_topup_eddy_volume(void);
    //bool distortion_correction(const std::string& file_name);
    std::filesystem::path find_topup_reverse_pe(void);
    bool get_rev_pe(std::filesystem::path other_src);
    bool run_topup(void);
    bool run_applytopup(std::string exec = std::string());
    bool run_eddy(std::string exec = std::string());
    bool load_existing_corrections(void);
private:
    bool read_b0(std::vector<tipl::image<3> >& b0) const;
    bool run_plugin(std::string exec_name,
                    std::string keyword,
                    size_t total_keyword_count,std::vector<std::string> param,
                    const std::filesystem::path& working_dir,
                    std::filesystem::path exec,
                    std::function<bool(void)> check = nullptr);
    bool generate_topup_b0_acq_files(std::vector<tipl::image<3> >& b0,
                                     std::vector<tipl::image<3> >& rev_b0,
                                     std::filesystem::path& b0_appa_file,
                                     std::string& report);
    bool load_topup_eddy_result(void);
public:
    bool command(std::vector<std::string> cmd);
    bool run_steps(const std::string& reg_file_name,const std::string& steps);
public:
    bool load_from_file(std::vector<std::shared_ptr<DwiHeader> >& dwi_files,bool sort_btable);
    bool load_from_file(const std::vector<std::filesystem::path>& nii_names,bool need_bval_bvec);
    bool load_from_file(const std::filesystem::path& dwi_file_name);
    bool save_to_file(const std::filesystem::path& dwi_file_name);
    bool save_nii_for_applytopup_or_eddy(bool include_rev) const;
    bool save_mask_nii(const std::filesystem::path& nifti_file_name) const;
    bool save_b0_to_nii(const std::filesystem::path& nifti_file_name) const;
    bool save_dwi_sum_to_nii(const std::filesystem::path& nifti_file_name) const;
    bool save_b_table(const std::filesystem::path& file_name) const;
    bool save_bval(const std::filesystem::path& file_name) const;
    bool save_bvec(const std::filesystem::path& file_name) const;
    bool load_bval_or_bvec(const std::filesystem::path& file_name,bool bvec); // replaces the current b-values or b-vectors (FSL format)
public:
    template<typename ...ProcessList>
    bool reconstruct2(const char* prog_title)
    {
        // initialization
        voxel.load_from_src(*this);
        if(!voxel.init_process<ProcessList...>())
        {
            error_msg = "reconstruction canceled";
            return false;
        }
        // reconstruction

        try
        {
            if(voxel.run(prog_title))
                return true;
            error_msg = "reconstruction canceled";
            return false;
        }
        catch(std::exception& error)
        {
            error_msg = error.what();
        }
        catch(...)
        {
            error_msg = "unknown error";
        }
        return false;
    }
    void check_output_file_name(void);
    bool save_fib(void);
    bool reconstruction(void);
    bool reconstruction_hist(void);



};

#endif//IMAGE_MODEL_HPP
