#ifndef BASIC_VOXEL_HPP
#define BASIC_VOXEL_HPP
#include <string>
#include "zlib.h"
#include "TIPL/tipl.hpp"
#include "tessellated_icosahedron.hpp"
// the sorted index where each shell starts (b > 100), and whether the scheme is DSI (basic_voxel.cpp)
void calculate_shell(std::vector<float> sorted_bvalues,std::vector<unsigned int>& shell);
bool is_dsi(const std::vector<float>& bvalues);


struct src_data;
struct VoxelParam;
class Voxel;
struct VoxelData;
struct HistData;
class BaseProcess
{
public:
    BaseProcess(void) {}
    virtual bool needed(Voxel&) {return true;}
    virtual void init(Voxel&) {}
    virtual void run(Voxel&, VoxelData&) {}
    virtual void run_hist(Voxel&,HistData&) {}
    virtual void end(Voxel&,tipl::io::gz_mat_write&) {}    
    virtual ~BaseProcess(void) {}
};


struct VoxelData
{
    size_t voxel_index;
    std::vector<float> space;
    std::vector<float> odf;
    std::vector<float> fa;
    std::vector<float> rdi;
    tipl::matrix<3,3,float> jacobian;

    void init(void)
    {
        std::fill(fa.begin(),fa.end(),0.0);
    }
};

struct HistData
{
public:
    tipl::image<2,unsigned char> I,I_mask;
    tipl::vector<2,int> from,to;
public:
    enum {dx = 0,dy = 1,dxx = 2,dyy = 3,dxy = 4};
    std::vector<tipl::image<2> > other_maps;
public:
    void init(void)
    {
        I.clear();
        I_mask.clear();
        other_maps.clear();
        other_maps.resize(10);
    }
};


struct src_data;
class Voxel
{
private:
    std::vector<std::shared_ptr<BaseProcess> > process_list;
    std::vector<std::string> process_name;
public:
    tipl::shape<3> dim;
    tipl::vector<3> vs;
    template<typename T>
    auto bind(const T& I) const // a nifti output; template space (qsdr) is marked as mni
    {
        return std::tie(vs,trans_to_mni,qsdr,I);
    }
public:
    tipl::image<3,unsigned char> mask;
public:
    std::vector<const float*> dwi_data;
    std::vector<tipl::vector<3,float> > bvectors;
    std::vector<float> bvalues;
    std::vector<tipl::image<3> > dwi_output; // qsdr --other_output=dwi: the scheme-balanced dwi, saved by save_fib as a 4D nifti with bval and bvec

    std::string intro,report,steps;
    std::ostringstream recon_report, step_report;
    unsigned int thread_count = tipl::max_thread_count;
    void load_from_src(src_data& image_model);
public:
    unsigned char method_id;
    float param[3] = {1.25f,3000.0f,0.05f};
    tessellated_icosahedron ti;
public:
    std::string file_name;
    unsigned int max_fiber_number = 3;
    std::vector<std::string> file_list;
public:
    std::string other_output;
    bool needs(const char* metric)
    {
        if(other_output == "all") // every metric except debug, the large dwi, and the fixel format
            return std::string(metric) != "debug" && std::string(metric) != "dwi" && std::string(metric) != "fixel";
        std::istringstream in(other_output);
        std::string m;
        while(std::getline(in,m,','))
            if(m == metric)
                return true;
        return false;
    }
public:
    tipl::image<2,unsigned char> hist_image;
    unsigned int hist_downsampling = 4;
    unsigned int hist_raw_smoothing = 4;
    unsigned int hist_tensor_smoothing = 8;
    bool is_histology = false;
    unsigned int crop_size = 1024;
    unsigned int margin = 128;
public:// DTI
    bool dti_ignore_high_b = true;
public://used in GQI
    bool r2_weighted = false;// used in GQI only
    std::vector<tipl::vector<3,float> > q_vectors; // set by GQI_Recon; empty without diffusion signals (e.g. an odf template)
    float odf_at(const VoxelData& data,tipl::vector<3,float> u) const; // the gqi odf at direction u
public://used in GQI
    std::vector<unsigned int> shell;
    std::string qsdr_dwi_scheme; // --qsdr_dwi_scheme, e.g. o4,o5,o6: the fold of each shell (ascending b) in the exported dwi
public:// manual alignment used in QSDR
    bool manual_alignment = false;
    tipl::affine_param<float> qsdr_arg;
public:// used in QSDR
    tipl::matrix<4,4> trans_to_mni = tipl::identity_matrix();
    size_t template_id = 0;
    bool qsdr = false;
    float R2 = 0.0f;
    float qsdr_reso = 1.0f;
    tipl::reg::cdm_param reg_param;
public:
    tipl::vector<3> partial_min,partial_max;
public: // for QSDR associated T1WT2W
    std::vector<tipl::image<3> > other_image;
    std::vector<std::string> other_image_name;
    std::vector<tipl::transformation_matrix<float> > other_image_trans;
    std::vector<tipl::vector<3> > other_image_voxel_size;
public: // for t1w qsdr
    tipl::image<3> other_modality_subject;
    std::string other_modality_template;
    tipl::transformation_matrix<float> other_modality_trans;
    tipl::vector<3> other_modality_vs;
public: // for fib evaluation
    tipl::image<3> fib_fa;
    std::vector<tipl::vector<3> > fib_dir;
public:
    float z0 = 1.0f;
    // other information for second pass processing
    std::vector<float> response_function,free_water_diffusion;
    tipl::image<3> qa_map,iso_map;
public:// for template creation
    std::vector<std::vector<float> > template_odfs;
    std::vector<tipl::image<3> > template_metrics;
    std::vector<std::string> template_metrics_name;
    std::string template_file_name;
public:
    std::vector<VoxelData> voxel_data;
    std::vector<HistData> hist_data;
public:
    template<typename T,typename ...Ts>
    void add_process(void)
    {
        auto new_process = std::make_shared<T>();
        if(new_process->needed(*this))
        {
            process_list.push_back(new_process);
            process_name.push_back(std::string());
            std::istringstream in(typeid(T).name());
            while(in)
                in >> process_name.back();
        }
        if constexpr (sizeof...(Ts) > 0) {
            add_process<Ts...>();
        }
    }
    template<typename ...Ts>
    bool init_process(void)
    {
        process_list.clear();
        process_name.clear();
        add_process<Ts...>();
        return init();
    }
public:
    bool init(void);
    bool run(const char* title);
    bool run_hist(void);
    bool end(tipl::io::gz_mat_write& writer);
    BaseProcess* get(unsigned int index);
};




#endif//BASIC_VOXEL_HPP
