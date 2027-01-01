#ifndef ODF_TRANSFORMATION_PROCESS_HPP
#define ODF_TRANSFORMATION_PROCESS_HPP
#include "basic_process.hpp"
#include "basic_voxel.hpp"

class ReadDWIData : public BaseProcess{
public:
    virtual void run(Voxel& voxel, VoxelData& data)
    {
        data.space.resize(voxel.dwi_data.size());
        for (unsigned int index = 0; index < data.space.size(); ++index)
            data.space[index] = voxel.dwi_data[index][data.voxel_index];
    }
};
// normalized angular weights of the dwi [from,to) of a shell at direction dir, a gaussian of 0.08 rad width
// (scheme balance, b-table conversion, and the qsdr dwi output)
inline std::vector<double> shell_weights(const std::vector<tipl::vector<3,float> >& bvectors,unsigned int from,unsigned int to,const tipl::vector<3,float>& dir)
{
    std::vector<double> t;
    for(unsigned int j = from;j < to;++j)
    {
        double angle = std::acos(std::min<double>(1.0,std::abs(double(dir*bvectors[j]))))/0.08;
        t.push_back(std::exp(-2.0*angle*angle));
    }
    tipl::multiply_constant(t,1.0/tipl::sum(t));
    return t;
}
// the reference levels of a shell (fit; receive-coil shading corrected beforehand by bias_field_correction): free-water level B (S_water),
// isotropic level I, anisotropic level A, noise level s_noise, and the soft-thresholded spread s_tilde_A of the anisotropic core; with a b0 S0,
// also core b0 levels (S0_ani, S0_iso, S0_water) for exact 2x2 linear unmixing (f_ani + f_iso + f_water + f_void = 1) and tissue excess
// attenuations u_A, u_I (Eq. 5) for normalized two-branch Gamma shell conversion (gamma=1 shared by anisotropic and free water, gamma=2 isotropic)
struct src_data;
std::vector<float> get_outlier_limited_iso(const float* iso_ptr,size_t n); // 1/b0, its dark voxels capped (group_connectometry_analysis.cpp)
struct tissue_model
{
    float B = 0.0f,I = 0.0f,A = 0.0f,s_noise = 0.0f,s_tilde_A = 0.0f;
    float S0_ani = 0.0f,S0_iso = 0.0f,S0_water = 0.0f;
    float u_A = 0.0f,u_I = 0.0f; // the attenuation of the anisotropic and isotropic cores (S0/m = 1+u_A and (1+u_I)^2)
    float med_mn = 0.0f,t_gm = 0.0f,t_iso = 0.0f; // binary MDM tree thresholds (without b0: in_iso_core for signal drift correction)
    bool has_b0 = false;
    bool in_iso_core(float m,float s2) const
    {
        return m > t_gm && std::sqrt(s2)/std::max(m+med_mn,1e-12f) <= t_iso;
    }
    // four-component signal-fraction unmixing: fA + fI + fW + fVoid = 1 (w0 = get_outlier_limited_iso(S0) with b0, else 1)
    void unmix(float m,float s2,float b0,float w0,float& fA,float& fI,float& fW,float& fVoid) const
    {
        if(!(m > 0.0f) || (has_b0 && !(b0 > 0.0f)))
        {
            fA = fI = fW = 0.0f;
            fVoid = 1.0f;
            return;
        }
        double s_tilde = std::max(std::sqrt(double(s2))-double(s_noise),0.0)*double(w0); // Eq. 3 (w0 = 1 without b0)
        double fa = std::clamp(s_tilde/std::max(double(s_tilde_A),1e-12),0.0,1.0);
        double fw = 0.0,fi = 0.0;
        if(has_b0)
        {
            double r0 = double(b0)-fa*double(S0_ani),rm = double(m)-fa*double(A);
            double det = double(S0_water)*double(I)-double(B)*double(S0_iso); // > 0 unless the free-water core is degenerate
            fw = det > 1e-6 ? std::clamp((r0*double(I)-rm*double(S0_iso))/det,0.0,1.0-fa) : 0.0;
            fi = std::clamp((rm-fw*double(B))/std::max(double(I),1e-6),0.0,1.0-fa-fw);
        }
        else
            fi = std::clamp((double(m)-fa*double(A)-(1.0-fa)*double(B))/std::max(double(I-B),1e-6),0.0,1.0-fa);
        fA = float(fa);
        fI = float(fi);
        fW = float(fw);
        fVoid = float(std::clamp(1.0-fa-fi-fw,0.0,1.0));
    }
    size_t nearest(const std::vector<tissue_model>& shells) const // the shell nearest in attenuation (|ln| of the u ratios)
    {
        auto distance = [&](const tissue_model& t)
        {
            return std::fabs(std::log(std::max(t.u_A,1e-8f)/std::max(u_A,1e-8f))) +
                   std::fabs(std::log(std::max(t.u_I,1e-8f)/std::max(u_I,1e-8f)));
        };
        return size_t(std::min_element(shells.begin(),shells.end(),[&](const auto& x,const auto& y){return distance(x) < distance(y);})-shells.begin());
    }
    // fits the levels to the per-voxel mean m and sample variance s2 of a shell over the brain (with the per-voxel b0, also u_A and u_I);
    // the src version takes the dwi vols of a shell, and with target, out appends the shell converted to its attenuation (image_model.cpp)
    void fit(const std::vector<float>& m,const std::vector<float>& s2,const std::vector<float>& b0 = {});
    bool fit(const src_data& src,const std::vector<size_t>& vols,const tissue_model* target = nullptr,std::vector<tipl::image<3> >* out = nullptr);
};
// groups b-values >= 500 into shells, starting a new shell at a b-value more than 100 above the current shell mean (DSI: all b >= 100
// in one shell; image_model.cpp)
void group_shells(const std::vector<float>& bvalues,bool dsi,std::vector<int>& shell_id,std::vector<float>& shell_b,std::vector<std::vector<size_t> >& shell_vols);
// --other_output=anif,isof,waterf,voidf: each voxel's anisotropic (anif), isotropic (isof), free-water (waterf), and void (voidf) signal
// fractions from the mean, variance, and b0 of each shell, averaged over the shells; fitted at the end over the output-space mask
class TissueFraction : public BaseProcess{
    static constexpr const char* names[4] = {"anif","isof","waterf","voidf"};
    std::vector<std::vector<size_t> > shells; // the dwi of each shell with at least two dwi (five or more shells: one DSI shell)
    std::vector<size_t> b0_vols; // b < 100 volumes used to compute S0
    std::vector<std::vector<float> > m,s2; // the per-voxel mean and sample variance of each shell
    std::vector<float> b0; // the per-voxel mean b0 (empty if no b0 volume is present)
public:
    virtual bool needed(Voxel& voxel)
    {
        return std::any_of(names,names+4,[&](const char* name){return voxel.needs(name);});
    }
    virtual void init(Voxel& voxel)
    {
        std::vector<int> shell_id;
        std::vector<float> shell_b;
        group_shells(voxel.bvalues,false,shell_id,shell_b,shells);
        if(shells.size() >= 5)
            group_shells(voxel.bvalues,true,shell_id,shell_b,shells);
        shells.erase(std::remove_if(shells.begin(),shells.end(),[](const auto& each){return each.size() < 2;}),shells.end());
        b0_vols.clear();
        for(size_t i = 0;i < voxel.bvalues.size();++i)
            if(voxel.bvalues[i] < 100.0f)
                b0_vols.push_back(i);
        m.assign(shells.size(),std::vector<float>(voxel.dim.size()));
        s2 = m;
        b0.assign(b0_vols.empty() ? 0 : voxel.dim.size(),0.0f);
    }
    virtual void run(Voxel& voxel, VoxelData& data)
    {
        if(!b0_vols.empty())
        {
            double sum = 0.0;
            for(auto i : b0_vols)
                sum += data.space[i];
            b0[data.voxel_index] = float(sum/double(b0_vols.size()));
        }
        for(size_t k = 0;k < shells.size();++k)
        {
            double sum = 0.0,sum2 = 0.0,n = double(shells[k].size());
            for(auto i : shells[k])
            {
                sum += data.space[i];
                sum2 += double(data.space[i])*data.space[i];
            }
            m[k][data.voxel_index] = float(sum/n);
            s2[k][data.voxel_index] = float(std::max(0.0,(sum2-sum*sum/n)/(n-1.0))); // rounding can make a constant voxel negative, and sqrt then NaN
        }
    }
    virtual void end(Voxel& voxel,tipl::io::gz_mat_write& mat_writer)
    {
        if(shells.empty())
            return;
        auto vox = tipl::get_sparse_index(voxel.mask);
        std::vector<std::vector<float> > out(4,std::vector<float>(voxel.dim.size()));
        std::vector<float> b0k,w(vox.size(),1.0f);
        if(!b0.empty())
        {
            b0k.resize(vox.size());
            for(size_t j = 0;j < vox.size();++j)
                b0k[j] = b0[vox[j]];
            w = get_outlier_limited_iso(b0k.data(),b0k.size());
        }
        float inv_shells = 1.0f/float(shells.size());
        for(size_t k = 0;k < shells.size();++k)
        {
            std::vector<float> mk(vox.size()),sk(vox.size());
            for(size_t j = 0;j < vox.size();++j)
                mk[j] = m[k][vox[j]],sk[j] = s2[k][vox[j]];
            tissue_model t;
            t.fit(mk,sk,b0k);
            for(size_t j = 0;j < vox.size();++j)
            {
                float f[4];
                t.unmix(mk[j],sk[j],b0k.empty() ? 0.0f : b0k[j],w[j],f[0],f[1],f[2],f[3]);
                for(int i = 0;i < 4;++i)
                    out[i][vox[j]] += f[i]*inv_shells;
            }
        }
        for(int i = 0;i < 4;++i)
            if(voxel.needs(names[i]))
                mat_writer.write<tipl::io::masked_sloped>(names[i],out[i],voxel.dim.plane_size());
    }
};
class BalanceScheme : public BaseProcess{
public:
    // the fold (5f^2+1 directions) of each shell in ascending b, e.g. "o3,o4", or with b also its b-value, e.g. "b1000o3,b2000o4"; false if malformed
    static bool parse_scheme(const std::string& scheme,std::vector<unsigned short>& fold,std::vector<float>* b = nullptr)
    {
        for(const auto& each : tipl::split(scheme,','))
        {
            float bv = 0.0f;
            unsigned short f = 0;
            if(b ? std::sscanf(each.c_str(),"b%fo%hu",&bv,&f) != 2 : std::sscanf(each.c_str(),"o%hu",&f) != 1)
                return false;
            fold.push_back(f);
            if(b)
                b->push_back(bv);
        }
        return !fold.empty();
    }
    std::vector<unsigned short> fold; // the fold of each shell (scheme_balance, --qsdr_dwi_scheme); empty: by b-value
private:
    std::vector<float> scale; // the gqi weight of each balanced signal
    std::vector<unsigned int> shell,new_shell; // where each shell starts in the native and balanced b-table, ending with the dwi count
public:
    std::vector<float> trans; // the interpolation (new x old dwi, each row sums to one), also used by src_data::scheme_balance
private:
    std::vector<tipl::vector<3,float> > src_bvectors; // qsdr --other_output=dwi: the native directions
public:
    virtual bool needed(Voxel& voxel)
    {
        return voxel.shell.size() < 5; // shell schemes, including those already balanced by scheme_balance
    }
    // balances the voxel b-table and gets the gqi scale of the balanced signals; a b-table whose every shell already has the balanced
    // direction count is kept; only the voxel copy of the b-table changes: the src b-table and dwi are untouched
    virtual void init(Voxel& voxel)
    {
        unsigned int old_q_count = uint32_t(voxel.dwi_data.size());
        if(voxel.qsdr && voxel.needs("dwi") && !voxel.shell.empty())
        {
            src_bvectors = voxel.bvectors;
            parse_scheme(voxel.qsdr_dwi_scheme,fold);
        }
        shell = voxel.shell;
        shell.push_back(old_q_count);
        new_shell.clear();
        bool b0 = voxel.bvalues.front() == 0.0f,balanced = true; // the b0 keeps the first row
        std::vector<float> new_bvalues(b0);
        std::vector<tipl::vector<3,float> > new_bvectors(b0);
        if(b0)
        {
            trans.resize(old_q_count);
            trans[0] = 1.0f;
        }
        for(unsigned int k = 0;k+1 < shell.size();++k)
        {
            unsigned int from = shell[k],to = shell[k+1];
            new_shell.push_back(uint32_t(new_bvalues.size()));
            float b = tipl::mean(voxel.bvalues.begin()+from,voxel.bvalues.begin()+to); // the shell b-value sets the balanced direction count
            tessellated_icosahedron new_dir(k < fold.size() ? fold[k] : b > 2500.0f ? 6 : b > 1500.0f ? 5 : b > 500.0f ? 4 : 3); // by default 181, 126, 81, or 46 directions
            balanced = balanced && to-from == new_dir.half_vertices_count;
            for(unsigned int i = 0;i < new_dir.half_vertices_count;++i)
            {
                auto t = shell_weights(voxel.bvectors,from,to,new_dir.vertices[i]);
                trans.resize(trans.size()+old_q_count);
                std::copy(t.begin(),t.end(),trans.end()-old_q_count+from);
                new_bvalues.push_back(float(std::inner_product(t.begin(),t.end(),voxel.bvalues.begin()+from,0.0)));
                new_bvectors.push_back(new_dir.vertices[i]);
            }
        }
        new_shell.push_back(uint32_t(new_bvalues.size()));
        if(balanced) // the shells keep their positions
            trans.clear(),new_shell = shell;
        else
        {
            voxel.bvalues.swap(new_bvalues);
            voxel.bvectors.swap(new_bvectors);
        }
        // the gqi scale b_k/(n_k*B) (b0 none): each shell sampled uniformly on its q-space surface, B the sum of shell b-values
        {
            double sum_b = 0.0;
            scale.resize(voxel.bvalues.size());
            for(unsigned int k = 0;k+1 < new_shell.size();++k)
            {
                unsigned int from = new_shell[k],to = new_shell[k+1];
                double b = tipl::mean(voxel.bvalues.begin()+from,voxel.bvalues.begin()+to);
                sum_b += b;
                std::fill(scale.begin()+from,scale.begin()+to,float(b/double(to-from)));
            }
            tipl::multiply_constant(scale.begin(),scale.end(),float(1.0/sum_b));
        }
        if(!src_bvectors.empty()) // the template-space dwi under the balanced b-table (voxel.bvalues/bvectors), saved by save_fib as a nifti with bval and bvec
            voxel.dwi_output.assign(scale.size(),tipl::image<3>(voxel.dim));
    }
    virtual void run(Voxel& voxel, VoxelData& data)
    {
        if(!src_bvectors.empty()) // zero outside the native fov or at singular Jacobian
        {
            auto grad_trans = data.jacobian;
            if(grad_trans.inv())
            {
                tipl::mat::transpose(grad_trans.begin(),tipl::dim<3,3>());
                for(unsigned int j = 0;j < new_shell[0];++j) // b0
                    voxel.dwi_output[j][data.voxel_index] = data.space[j];
                for(unsigned int k = 0;k+1 < shell.size();++k)
                {
                    unsigned int from = shell[k],to = shell[k+1];
                    for(unsigned int j = new_shell[k];j < new_shell[k+1];++j)
                    {
                        auto dir = voxel.bvectors[j]; // covector gradient transport: native normalize(J^-T g) preserves (J^-T g).(J v) = g.v
                        dir.rotate(grad_trans);
                        dir.normalize();
                        auto w = shell_weights(src_bvectors,from,to,dir);
                        voxel.dwi_output[j][data.voxel_index] = float(std::inner_product(w.begin(),w.end(),data.space.begin()+from,0.0));
                    }
                }
            }
        }
        if(!trans.empty())
        {
            std::vector<float> new_data(scale.size());
            data.space.swap(new_data);
            tipl::mat::vector_product(trans.begin(),new_data.begin(),data.space.begin(),tipl::shape<2>(scale.size(),voxel.dwi_data.size()));
        }
        for(size_t i = 0;i < scale.size();++i)
            data.space[i] *= scale[i];
    }
};

struct GeneralizedFA
{
    float operator()(const std::vector<float>& odf)
    {
        float m1 = 0.0;
        float m2 = 0.0;
        std::vector<float>::const_iterator iter = odf.begin();
        std::vector<float>::const_iterator end = odf.end();
        for (;iter != end; ++iter)
        {
            float t = *iter;
            m1 += t;
            m2 += t*t;
        }
        m1 *= m1;
        m1 /= float(odf.size());
        if (m2 == 0.0f)
            return 0.0f;
        return std::sqrt((float(odf.size()))/(float(odf.size())-1.0f)*(m2-m1)/m2);
    }
};

const unsigned int odf_block_size = 20000;
struct OutputODF : public BaseProcess
{
protected:
    std::vector<std::vector<float> > odf_data;
    std::vector<size_t> odf_index_map;
public:
    virtual bool needed(Voxel& voxel)
    {
        return voxel.needs("odf");
    }
    virtual void init(Voxel& voxel)
    {
        odf_data.clear();
        {
            voxel.step_report << "odf=checked" << std::endl;
            size_t total_count = 0;
            odf_index_map.resize(voxel.mask.size());
            for (size_t index = 0,sz = voxel.mask.size();index < sz;++index)
                if (voxel.mask[index])
                {
                    odf_index_map[index] = total_count;
                    ++total_count;
                }
            try
            {
                std::vector<unsigned int> size_list;
                while (1)
                {

                    if (total_count > odf_block_size)
                    {
                        size_list.push_back(odf_block_size);
                        total_count -= odf_block_size;
                    }
                    else
                    {
                        size_list.push_back(total_count);
                        break;
                    }
                }
                odf_data.resize(size_list.size());
                for (unsigned int index = 0;index < odf_data.size();++index)
                    odf_data[index].resize(size_t(size_list[index])*size_t(voxel.ti.half_vertices_count));
            }
            catch (...)
            {
                odf_data.clear();
                throw std::runtime_error("Memory not enough for creating an ODF containing fib file.");
            }
        }

    }
    virtual void run(Voxel& voxel,VoxelData& data)
    {
        if (data.fa[0] != 0.0f)
        {
            size_t odf_index = odf_index_map[data.voxel_index];
            std::copy(data.odf.begin(),data.odf.end(),
                      odf_data[odf_index/odf_block_size].begin() + (odf_index%odf_block_size)*(voxel.ti.half_vertices_count));
        }

    }
    virtual void end(Voxel& voxel,tipl::io::gz_mat_write& mat_writer)
    {
        for(auto& each : odf_data)
            tipl::multiply_constant(each.begin(),each.end(),voxel.z0);
        tipl::progress prog("odf",true);
        for (unsigned int index = 0;prog(index,odf_data.size());++index)
            mat_writer.write<tipl::io::sloped>((std::string("odf")+std::to_string(index)).c_str(),odf_data[index],voxel.ti.half_vertices_count);
        odf_data.clear();
    }
};


struct ODFLoader : public BaseProcess
{
    std::vector<size_t> index_mapping1;
    std::vector<size_t> index_mapping2;
public:
    virtual void init(Voxel& voxel)
    {
        //voxel.qa_scaling must be 1
        index_mapping1.resize(voxel.mask.size());
        index_mapping2.resize(voxel.mask.size());
        size_t voxel_index = 0;
        for(size_t i = 0;i < voxel.template_odfs.size();++i)
        {
            for(size_t j = 0;j < voxel.template_odfs[i].size();j += voxel.ti.half_vertices_count)
            {
                size_t k_end = j + voxel.ti.half_vertices_count;
                bool is_odf_zero = true;
                for(size_t k = j;k < k_end;++k)
                    if(voxel.template_odfs[i][k] != 0.0f)
                    {
                        is_odf_zero = false;
                        break;
                    }
                if(!is_odf_zero)
                    for(;voxel_index < index_mapping1.size();++voxel_index)
                        if(voxel.mask[voxel_index])
                            break;
                if(voxel_index >= index_mapping1.size())
                    break;
                index_mapping1[voxel_index] = i;
                index_mapping2[voxel_index] = j;
                ++voxel_index;
            }
        }
    }
    virtual void run(Voxel& voxel, VoxelData& data)
    {
        size_t cur_index = data.voxel_index;
        std::copy_n(voxel.template_odfs[index_mapping1[cur_index]].begin() +
                  int64_t(index_mapping2[cur_index]),int64_t(data.odf.size()),
                  data.odf.begin());

    }
    virtual void end(Voxel& voxel,tipl::io::gz_mat_write& mat_writer)
    {
        if (voxel.needs("odf"))
        {
            for (unsigned int index = 0;index < voxel.template_odfs.size();++index)
            {
                std::ostringstream out;
                out << "odf" << index;
                mat_writer.write<tipl::io::sloped>(out.str().c_str(),voxel.template_odfs[index],voxel.ti.half_vertices_count);
            }
        }
        mat_writer.write("trans",voxel.trans_to_mni);
        for(size_t i = 0;i < voxel.template_metrics.size();++i)
            mat_writer.write(voxel.template_metrics_name[i].c_str(),voxel.template_metrics[i]);
    }
};

// for normalization
class RecordQA  : public BaseProcess
{
public:
    virtual void init(Voxel& voxel)
    {
        voxel.qa_map.resize(voxel.dim);
        voxel.iso_map.resize(voxel.dim);
        voxel.qa_map = 0;
        voxel.iso_map = 0;
    }
    virtual void run(Voxel& voxel, VoxelData& data)
    {
        auto min_v = data.odf[0];
        auto max_v = data.odf[0];
        tipl::minmax_value(data.odf.begin(),data.odf.end(),min_v,max_v);
        voxel.qa_map[data.voxel_index] = max_v-min_v;
        voxel.iso_map[data.voxel_index] = min_v;
    }
};

struct SearchLocalMaximum
{
    std::vector<std::vector<unsigned short> > neighbor;
    void init(Voxel& voxel)
    {
        unsigned int half_odf_size = voxel.ti.half_vertices_count;
        unsigned int faces_count = uint32_t(voxel.ti.faces.size());
        neighbor.resize(voxel.ti.half_vertices_count);
        for (unsigned int index = 0;index < faces_count;++index)
        {
            unsigned short i1 = voxel.ti.faces[index][0];
            unsigned short i2 = voxel.ti.faces[index][1];
            unsigned short i3 = voxel.ti.faces[index][2];
            if (i1 >= half_odf_size)
                i1 -= half_odf_size;
            if (i2 >= half_odf_size)
                i2 -= half_odf_size;
            if (i3 >= half_odf_size)
                i3 -= half_odf_size;
            neighbor[i1].push_back(i2);
            neighbor[i1].push_back(i3);
            neighbor[i2].push_back(i1);
            neighbor[i2].push_back(i3);
            neighbor[i3].push_back(i1);
            neighbor[i3].push_back(i2);
        }
    }
    void search(const std::vector<float>& old_odf,std::map<float,unsigned short,std::greater<float> >& max_table)
    {
        max_table.clear();
        for (uint32_t index = 0;index < neighbor.size();++index)
        {
            float value = old_odf[index];
            bool is_max = true;
            std::vector<uint16_t>& nei = neighbor[index];
            for (unsigned int j = 0;j < nei.size();++j)
            {
                if (value < old_odf[nei[j]])
                {
                    is_max = false;
                    break;
                }
            }
            if (is_max)
                max_table[value] = index;
        }
    }
};

struct ODFShaping
{

    std::vector<std::vector<unsigned int> > shape_list;
    void init(tessellated_icosahedron& ti)
    {
        unsigned int half_odf_size = ti.half_vertices_count;
        shape_list.clear();
        for (unsigned int i = 0;i < half_odf_size;++i)
        {
            std::vector<float> cos_value(half_odf_size);
            for(unsigned int j = 0;j < half_odf_size;++j)
                cos_value[j] = std::fabs(ti.vertices_cos(i,j));
            shape_list.push_back(tipl::arg_sort(cos_value,std::greater<float>()));
        }
    }
    void shape(std::vector<float>& odf,uint16_t dir)
    {
        float cur_max = odf[dir];
        odf[dir] = 0.0f;
        const std::vector<unsigned int>& remove_list = shape_list[dir];
        for (unsigned int index = 1;index < remove_list.size();++index)
        {
            unsigned int pos = remove_list[index];
            cur_max = std::min<float>(odf[pos],cur_max);
            odf[pos] -= cur_max;
        }
    }
};

struct SaveMetrics : public BaseProcess
{
protected:
    SearchLocalMaximum lm;
    std::vector<tipl::image<3,unsigned short> > fixel; // refined fiber directions when "fixel" is requested, 0 where there is no fiber
    std::vector<tipl::image<3,short> > findex; // otherwise the odf vertex of each fiber
protected:
    tipl::image<3> iso,gfa;
    std::vector<tipl::image<3> > fa,rdi;
public:
    virtual void init(Voxel& voxel)
    {
        lm.init(voxel);

        voxel.z0 = 1.0f;
        fa.resize(voxel.max_fiber_number);
        for(auto& each : fa)
            each = std::move(tipl::image<3>(voxel.dim));

        if(voxel.needs("gfa"))
            gfa = std::move(tipl::image<3>(voxel.dim));
        iso = std::move(tipl::image<3>(voxel.dim));
        if(voxel.needs("rdi"))
        {
            float sigma = voxel.param[0]; //optimal 1.24
            for(float L = 0.2f;L <= sigma;L+= 0.2f)
                rdi.emplace_back(voxel.dim);
        }
        if(voxel.needs("fixel"))
            fixel.resize(voxel.max_fiber_number,tipl::image<3,unsigned short>(voxel.dim));
        else
            findex.resize(voxel.max_fiber_number,tipl::image<3,short>(voxel.dim));
    }
    virtual void run(Voxel& voxel, VoxelData& data)
    {
        float min_odf = tipl::min_value(data.odf.begin(),data.odf.end());
        if(!std::isfinite(min_odf) || min_odf < 0.0f)
            return;
        std::map<float,unsigned short,std::greater<float> > max_table;
        lm.search(data.odf,max_table);
        auto iter = max_table.begin();
        auto end = max_table.end();
        for (unsigned int index = 0;iter != end && index < voxel.max_fiber_number;++index,++iter)
        {
            data.fa[index] = iter->first - min_odf;
            if(fixel.empty())
            {
                findex[index][data.voxel_index] = short(iter->second);
                continue;
            }
            tipl::vector<3,float> d(voxel.ti.vertices[iter->second]);
            fixel[index][data.voxel_index] = encode_fixel(d);
            if(voxel.q_vectors.empty()) // an odf template: no diffusion signals to refine on
                continue;
            // refine the peak on the gqi odf: a quadratic fit of 9 tangent-plane samples (spacing h) around the seed d,
            // accepted only as a maximum within the seed's one-ring (radius r) that does not lower the odf
            tipl::vector<3,float> e1(d.normal()),e2(d.cross_product(e1));
            auto f = [&](float a,float b)
            {
                auto u = d+e1*a+e2*b;
                u.normalize();
                return voxel.odf_at(data,u);
            };
            float r = std::sqrt(4.0f*float(M_PI)/float(voxel.ti.vertices_count)),h = r*0.5f,f0 = data.odf[iter->second];
            float p = f(h,0.0f),m = f(-h,0.0f),gx = (p-m)/(2.0f*h),hxx = (p+m-2.0f*f0)/(h*h);
            p = f(0.0f,h);
            m = f(0.0f,-h);
            float gy = (p-m)/(2.0f*h),hyy = (p+m-2.0f*f0)/(h*h),hxy = (f(h,h)-f(h,-h)-f(-h,h)+f(-h,-h))/(4.0f*h*h);
            float det = hxx*hyy-hxy*hxy,a = (hxy*gy-hyy*gx)/det,b = (hxy*gx-hxx*gy)/det;
            auto u = d+e1*a+e2*b;
            u.normalize();
            if(hxx < 0.0f && det > 0.0f && a*a+b*b <= r*r && voxel.odf_at(data,u) >= f0)
                fixel[index][data.voxel_index] = encode_fixel(u);
        }

        iso[data.voxel_index] = min_odf;

        if(!gfa.empty())
            gfa[data.voxel_index] = GeneralizedFA()(data.odf);

        for (unsigned int index = 0;index < voxel.max_fiber_number;++index)
            fa[index][data.voxel_index] = data.fa[index];

        if(!rdi.empty())
            for (unsigned int index = 0;index < data.rdi.size();++index)
                rdi[index][data.voxel_index] = data.rdi[index];
    }
    virtual void end(Voxel& voxel,tipl::io::gz_mat_write& mat_writer)
    {
        {
            float max_qa = tipl::max_value(fa[0]);
            if(max_qa != 0.0f)
                voxel.z0 = float(1.0/double(max_qa));
        }

        mat_writer.write<tipl::io::masked_sloped>("iso",iso*=voxel.z0,voxel.dim.plane_size());
        for (unsigned int index = 0;index < voxel.max_fiber_number;++index)
            mat_writer.write<tipl::io::masked_sloped>("fa" + std::to_string(index),fa[index]*=voxel.z0,voxel.dim.plane_size());
        mat_writer.write<tipl::io::masked_sloped>("gfa",gfa,voxel.dim.plane_size());

        if(!rdi.empty())
        {
            for(auto& each : rdi)
                each *= voxel.z0;

            float L = 0.2f;
            mat_writer.write<tipl::io::masked_sloped>("rdi",rdi[0],voxel.dim.plane_size());
            if(voxel.shell.size() > 1)
            {
                for(unsigned int i = 0;i < rdi[0].size();++i)
                for(unsigned int j = 0;j < rdi.size();++j)
                    rdi[j][i] = rdi.back()[i]-rdi[j][i];
                L = 0.2f;
                for(unsigned int i = 0;i+1 < rdi.size();++i,L += 0.2f)
                {
                    if(tipl::max_value(rdi[i]) < 0.1f)
                        break;
                    std::ostringstream out2;
                    out2.precision(2);
                    out2 << "nrdi" << std::setfill('0') << std::setw(2) << int(L*10) << "L";
                    mat_writer.write<tipl::io::masked_sloped>(out2.str(),rdi[i],voxel.dim.plane_size());
                }
            }
        }
        for (unsigned int index = 0;index < fixel.size();++index)
            mat_writer.write<tipl::io::masked>("fixel" + std::to_string(index),fixel[index],voxel.dim.plane_size());
        for (unsigned int index = 0;index < findex.size();++index)
            mat_writer.write<tipl::io::masked>("index" + std::to_string(index),findex[index],voxel.dim.plane_size());

    }
};



#endif//ODF_TRANSFORMATION_PROCESS_HPP
