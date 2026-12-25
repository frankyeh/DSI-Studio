#include <QBuffer>
#include <QImageReader>
#include <QFile>
#include <QTextStream>
#include <numeric>
#include <limits>
#include <mutex>
#include "img.hpp"
std::map<std::string,std::string> dicom_dictionary;
extern std::vector<std::vector<std::string> > unet_http;
extern std::vector<std::string> template_name_list;
std::filesystem::path download_model(const std::string& name,std::string& error_msg,const char* subdir = "model");
bool download_unet_model(tipl::ml3d::tissue_seg& unet,const std::string& name);

#ifndef __CUDACC__
void image_info::dense::forward(const float* x,float* y,bool leaky) const
{
    for(int o = 0;o < out;++o)
    {
        const float* wr = w.data()+size_t(o)*size_t(in);
        float sum = b[size_t(o)];
        for(int i = 0;i < in;++i)
            sum += wr[i]*x[i];
        y[o] = (leaky && sum < 0.0f) ? sum*0.01f : sum;
    }
}

std::vector<char> image_info::octahedral_seq(int rot_idx)
{
    // matches SO(3)_oct enumeration order (det=+1, identity at rot_idx=3)
    static const std::array<std::vector<char>,24> table = {{
        {0,1},       {0,2},       {1,2},       {},
        {0,1,2,4},   {0,4},       {2,4},       {1,4},
        {0,1,2,3},   {1,3},       {0,3},       {2,3},
        {1,2,3,4},   {0,1,3,4},   {0,2,3,4},   {3,4},
        {0,2,3,5},   {1,2,3,5},   {0,1,3,5},   {3,5},
        {0,1,2,5},   {2,5},       {1,5},       {0,5}
    }};
    return (rot_idx < 0 || rot_idx >= 24) ? std::vector<char>{} : table[size_t(rot_idx)];
}

std::string image_info::orientation_cmd(int rot_idx)
{
    static constexpr const char* names[6] = {"flip_x","flip_y","flip_z","swap_xy","swap_yz","swap_xz"};
    std::string out;
    for(char op : octahedral_seq(rot_idx))
    {
        if(op < 0 || op >= 6)
            continue;
        if(!out.empty())
            out += '+';
        out += names[size_t(op)];
    }
    return out;
}

void image_info::softmax_vec(const float* logits,float* probs,int n,float temp)
{
    const float inv_t = 1.0f/std::max(1e-3f,temp);
    float mx = logits[0]*inv_t;
    for(int i = 1;i < n;++i)
        mx = std::max(mx,logits[i]*inv_t);
    float sum = 0.0f;
    for(int i = 0;i < n;++i)
        sum += (probs[i] = std::exp(logits[i]*inv_t-mx));
    const float inv_s = sum > 0.0f ? 1.0f/sum : 0.0f;
    for(int i = 0;i < n;++i)
        probs[i] *= inv_s;
}

void image_info::rotate_cube_and_vs(const std::vector<float>& src,std::array<float,3>& rv,int rot_idx,std::vector<float>& dst)
{
    dst = src;
    const auto seq = octahedral_seq(rot_idx);
    for(int c = 0;c < 3;++c)
    {
        auto view = tipl::make_image(dst.data()+size_t(c)*32768,tipl::shape<3>(32,32,32));
        for(char op : seq)
            tipl::flip(view,op);
    }
    for(char op : seq)
        if(op >= 3)
        {
            const int a = op == 4 ? 1 : 0,b = op == 3 ? 1 : 2;
            std::swap(rv[size_t(a)],rv[size_t(b)]);
        }
}

void image_info::run_mlp(const std::vector<dense>& layers,std::vector<float>& cur,std::vector<float>& next)
{
    for(size_t i = 0;i < layers.size();++i)
    {
        next.resize(size_t(layers[i].out));
        layers[i].forward(cur.data(),next.data(),i+1 < layers.size());
        cur.swap(next);
    }
}

bool image_info::prepare_cube_from_iso(const tipl::image<3,float>& iso,const tipl::shape<3>& orig_shape,const tipl::vector<3>& vs,float step,cube_features& feat)
{
    const int tx = int(iso.width()),ty = int(iso.height()),tz = int(iso.depth());
    const float scale = 32.0f/float(std::max({tx,ty,tz}));
    const int cz = std::clamp(int(std::lround(float(tz)*scale)),2,32);
    const int cy = std::clamp(int(std::lround(float(ty)*scale)),2,32);
    const int cx = std::clamp(int(std::lround(float(tx)*scale)),2,32);
    tipl::image<3,float> sub(tipl::shape<3>(cx,cy,cz));
    resample_trilinear(iso,sub,cx,cy,cz);

    constexpr int N3 = 32*32*32;
    feat.ch3.assign(size_t(3*N3),0.0f);
    std::vector<float> I32(size_t(N3),0.0f),pos;
    pos.reserve(N3/2);
    const int z0 = (32-cz)/2,y0 = (32-cy)/2,x0 = (32-cx)/2;
    for(int z = 0;z < cz;++z)
        for(int y = 0;y < cy;++y)
            for(int x = 0;x < cx;++x)
            {
                const float v = std::max(0.0f,sub.at(x,y,z));
                I32[size_t((z0+z)*1024+(y0+y)*32+(x0+x))] = v;
                if(v > 0.0f)
                    pos.push_back(v);
            }
    if(pos.size() < 32)
        return false;

    auto pct = [](std::vector<float>& vals,double q) -> float
    {
        if(vals.empty())
            return 0.0f;
        const size_t idx = std::min(vals.size()-1,size_t(q*double(vals.size()-1)));
        std::nth_element(vals.begin(),vals.begin()+idx,vals.end());
        return vals[idx];
    };
    const float p20 = pct(pos,0.20),inv_p99 = 1.0f/std::max(1e-5f,pct(pos,0.99));

    // separable 3D isotropic Gaussian (sigma=5.3) with reflect boundary matching scipy gaussian_filter
    std::vector<float> sm(size_t(N3),0.0f);
    {
        const float sigma = 5.3f;
        const int rad = std::min(15,int(std::ceil(4.0f*sigma)));
        std::vector<float> k(size_t(2*rad+1)),tmp(size_t(N3),0.0f);
        float sum = 0.0f;
        for(int i = -rad;i <= rad;++i)
            sum += (k[size_t(i+rad)] = std::exp(-0.5f*float(i*i)/(sigma*sigma)));
        for(float& v : k)
            v /= sum;
        auto reflect = [](int i)
        {
            while(i < 0 || i >= 32)
                i = i < 0 ? -i-1 : 63-i;
            return i;
        };
        auto pass = [&](const std::vector<float>& in,std::vector<float>& out,int ax)
        {
            for(int z = 0;z < 32;++z)
                for(int y = 0;y < 32;++y)
                    for(int x = 0;x < 32;++x)
                    {
                        float acc = 0.0f;
                        for(int d = -rad;d <= rad;++d)
                        {
                            const int ix = ax == 0 ? reflect(x+d) : x;
                            const int iy = ax == 1 ? reflect(y+d) : y;
                            const int iz = ax == 2 ? reflect(z+d) : z;
                            acc += k[size_t(d+rad)]*in[size_t(iz*1024+iy*32+ix)];
                        }
                        out[size_t(z*1024+y*32+x)] = acc;
                    }
        };
        pass(I32,tmp,0);
        pass(tmp,sm,1);
        pass(sm,tmp,2);
        sm.swap(tmp);
    }

    // 6-connected border flood-fill matching scipy binary_fill_holes
    auto fill_holes = [](tipl::image<3,unsigned char>& mask)
    {
        const int w = int(mask.width()),h = int(mask.height()),d = int(mask.depth());
        std::vector<unsigned char> vis(mask.size(),0);
        std::vector<int> q;
        q.reserve(mask.size()/4);
        auto push = [&](int x,int y,int z)
        {
            if(x < 0 || x >= w || y < 0 || y >= h || z < 0 || z >= d)
                return;
            const size_t idx = size_t((z*h+y)*w+x);
            if(mask[idx] || vis[idx])
                return;
            vis[idx] = 1;
            q.push_back(int(idx));
        };
        for(int y = 0;y < h;++y)
            for(int x = 0;x < w;++x)
                push(x,y,0),push(x,y,d-1);
        for(int z = 0;z < d;++z)
            for(int x = 0;x < w;++x)
                push(x,0,z),push(x,h-1,z);
        for(int z = 0;z < d;++z)
            for(int y = 0;y < h;++y)
                push(0,y,z),push(w-1,y,z);
        for(size_t head = 0;head < q.size();++head)
        {
            const int idx = q[head],x = idx%w,y = (idx/w)%h,z = idx/(w*h);
            push(x-1,y,z); push(x+1,y,z);
            push(x,y-1,z); push(x,y+1,z);
            push(x,y,z-1); push(x,y,z+1);
        }
        for(size_t i = 0;i < mask.size();++i)
            if(!mask[i] && !vis[i])
                mask[i] = 1;
    };

    std::vector<float> I_bc(size_t(N3),0.0f),bc_pos;
    bc_pos.reserve(pos.size());
    tipl::image<3,unsigned char> H_img(tipl::shape<3>(32,32,32));
    const float h_th0 = std::max(1e-6f,p20*0.15f),sm_floor = std::max(1e-5f,p20*0.5f);
    for(int i = 0;i < N3;++i)
    {
        I_bc[size_t(i)] = I32[size_t(i)]/std::max(sm[size_t(i)],sm_floor);
        if(I_bc[size_t(i)] > 0.0f)
            bc_pos.push_back(I_bc[size_t(i)]);
        H_img[size_t(i)] = I32[size_t(i)] > h_th0 ? 1 : 0;
    }
    tipl::morphology::defragment(H_img);
    fill_holes(H_img);
    const size_t h_cnt1 = size_t(std::count(H_img.begin(),H_img.end(),1));
    if(h_cnt1 > 100 && bc_pos.size() > 100)
    {
        const float bc_p99 = pct(bc_pos,0.99);
        float mn = bc_p99,mx = 0.0f;
        for(float& v : bc_pos)
        {
            v = std::min(v,bc_p99);
            mn = std::min(mn,v);
            mx = std::max(mx,v);
        }
        float th = mn;
        if(mx > mn)
        {
            std::array<double,64> hist{};
            const double inv = 64.0/double(mx-mn);
            for(float v : bc_pos)
                hist[size_t(std::clamp(int((double(v)-double(mn))*inv),0,63))] += 1.0;
            double total_w = 0.0,total_m = 0.0,w0 = 0.0,m0 = 0.0,best = -1.0;
            for(int i = 0;i < 64;++i)
            {
                total_w += hist[size_t(i)];
                total_m += hist[size_t(i)]*(double(mn)+(double(i)+0.5)/inv);
            }
            int best_i = 0;
            for(int i = 0;i < 64;++i)
            {
                w0 += hist[size_t(i)];
                m0 += hist[size_t(i)]*(double(mn)+(double(i)+0.5)/inv);
                const double w1 = total_w-w0;
                if(w0 <= 0.0 || w1 <= 0.0)
                    continue;
                const double diff = total_m*(w0/total_w)-m0,var = (diff*diff)/(w0*w1);
                if(var > best)
                    best = var,best_i = i;
            }
            th = float(double(mn)+(double(best_i)+0.5)/inv);
        }
        tipl::image<3,unsigned char> H2(tipl::shape<3>(32,32,32));
        for(int i = 0;i < N3;++i)
            H2[size_t(i)] = I_bc[size_t(i)] > th*0.55f ? 1 : 0;
        tipl::morphology::defragment(H2);
        fill_holes(H2);
        if(float(std::count(H2.begin(),H2.end(),1)) >= 0.25f*float(h_cnt1))
            H_img.swap(H2);
    }

    // contrast-invariant rank map J inside H (average ties)
    std::vector<float> J(size_t(N3),0.0f);
    std::vector<int> h_idx;
    h_idx.reserve(N3/2);
    for(int i = 0;i < N3;++i)
        if(H_img[size_t(i)])
            h_idx.push_back(i);
    if(h_idx.size() > 16)
    {
        std::sort(h_idx.begin(),h_idx.end(),[&](int a,int b){return I_bc[size_t(a)] < I_bc[size_t(b)];});
        const float denom = std::max(1.0f,float(h_idx.size()-1));
        for(size_t i = 0;i < h_idx.size();)
        {
            size_t j = i+1;
            while(j < h_idx.size() && I_bc[size_t(h_idx[j])] == I_bc[size_t(h_idx[i])])
                ++j;
            const float avg_rank = 0.5f*float(i+j-1)/denom;
            for(size_t k = i;k < j;++k)
                J[size_t(h_idx[k])] = avg_rank;
            i = j;
        }
    }

    // isotropic 3D Sobel magnitude on J
    std::vector<float> E(size_t(N3),0.0f),e_pos,ls_h;
    e_pos.reserve(N3/2);
    {
        static constexpr float sm3[3] = {1.0f,2.0f,1.0f},df3[3] = {-1.0f,0.0f,1.0f};
        for(int z = 0;z < 32;++z)
            for(int y = 0;y < 32;++y)
                for(int x = 0;x < 32;++x)
                {
                    float sx = 0.0f,sy = 0.0f,sz = 0.0f;
                    for(int dz = -1;dz <= 1;++dz)
                        for(int dy = -1;dy <= 1;++dy)
                            for(int dx = -1;dx <= 1;++dx)
                            {
                                const float v = J[size_t(std::clamp(z+dz,0,31)*1024+std::clamp(y+dy,0,31)*32+std::clamp(x+dx,0,31))];
                                sx += df3[dx+1]*sm3[dy+1]*sm3[dz+1]*v;
                                sy += sm3[dx+1]*df3[dy+1]*sm3[dz+1]*v;
                                sz += sm3[dx+1]*sm3[dy+1]*df3[dz+1]*v;
                            }
                    const float mag = std::sqrt(sx*sx+sy*sy+sz*sz);
                    E[size_t(z*1024+y*32+x)] = mag;
                    if(mag > 0.0f)
                        e_pos.push_back(mag);
                }
    }
    const float inv_ep99 = 1.0f/std::max(1e-5f,e_pos.empty() ? 1.0f : pct(e_pos,0.99));

    ls_h.reserve(h_idx.size());
    size_t bg_tot = 0,bg_zero = 0;
    const float ls_floor = std::max(1e-5f,p20*0.1f);
    for(int i = 0;i < N3;++i)
    {
        feat.ch3[size_t(i)] = std::clamp(I32[size_t(i)]*inv_p99,0.0f,1.5f);
        feat.ch3[size_t(N3+i)] = std::clamp(E[size_t(i)]*inv_ep99,0.0f,1.5f);
        feat.ch3[size_t(2*N3+i)] = H_img[size_t(i)] ? 1.0f : 0.0f;
        if(H_img[size_t(i)])
            ls_h.push_back(std::log(std::max(sm[size_t(i)],ls_floor)));
        else
        {
            ++bg_tot;
            if(I32[size_t(i)] == 0.0f)
                ++bg_zero;
        }
    }
    const float vx = std::fabs(vs[0]),vy = std::fabs(vs[1]),vz = std::fabs(vs[2]);
    const float vmin = std::max(1e-5f,std::min({vx,vy,vz}));
    const float aniso = std::max({vx,vy,vz})/vmin;
    const int min_dim = int(std::min({orig_shape[0],orig_shape[1],orig_shape[2]}));
    feat.rel_vs = {vx/vmin,vy/vmin,vz/vmin};
    feat.scalars = {
        std::log10(std::max(1e-4f,step)),
        std::log10(std::max(1e-5f,std::cbrt(vx*vy*vz))),
        std::log10(std::max(1.0f,float(min_dim))),
        std::log10(std::max(1.0f,aniso)),
        ls_h.size() > 16 ? pct(ls_h,0.95)-pct(ls_h,0.05) : 0.0f,
        bg_tot ? float(bg_zero)/float(bg_tot) : 1.0f
    };
    feat.thin_slab = (min_dim <= 24 || aniso >= 4.0f);

    auto face_frac = [&](int axis,int coord) -> float
    {
        int hit = 0;
        for(int a = 0;a < 32;++a)
            for(int b = 0;b < 32;++b)
                hit += H_img.at(axis == 0 ? coord : a,axis == 1 ? coord : (axis == 0 ? a : b),axis == 2 ? coord : b) ? 1 : 0;
        return float(hit)/1024.0f;
    };
    feat.fov_truncated =
        face_frac(0,x0) > 0.05f || face_frac(0,x0+cx-1) > 0.05f ||
        face_frac(1,y0) > 0.05f || face_frac(1,y0+cy-1) > 0.05f ||
        face_frac(2,z0) > 0.05f || face_frac(2,z0+cz-1) > 0.05f;
    return true;
}

void image_info::score_views(const std::vector<float>& ch3,const std::array<float,3>& rel_vs,const std::vector<int>& ids,std::array<float,24>& logits) const
{
    if(ids.empty())
        return;
    // one outer par_for activates tipl::par_for_guard so inner convs run serially with zero spawn overhead
    tipl::par_for(ids.size(),[&](size_t k)
    {
        const int r = ids[k];
        tipl::ml3d::network net(scorer_arch_,3);
        net.init_image({32,32,32});
        net.allocate_param(const_cast<float*>(scorer_weights_.data()),false);
        std::vector<float> rot_buf(3*32768,0.0f),cur(387),next;
        std::array<float,3> rv = rel_vs;
        rotate_cube_and_vs(ch3,rv,r,rot_buf);
        net.forward(rot_buf.data(),nullptr);
        std::copy_n(net.out,384,cur.begin());
        for(int i = 0;i < 3;++i)
            cur[size_t(384+i)] = std::log2(std::clamp(rv[size_t(i)],1.0f,32.0f));
        run_mlp(scorer_mlp_,cur,next);
        logits[size_t(r)] = cur[0];
    },int(std::min<size_t>(ids.size(),size_t(std::min<int>(8,tipl::max_thread_count)))));
}

bool image_info::score_all_24(const std::vector<float>& ch3,const std::array<float,3>& rel_vs,std::array<float,24>& scores) const
{
    if(!is_loaded_ || ch3.size() != 3*32*32*32)
        return false;
    std::vector<int> ids(24);
    std::iota(ids.begin(),ids.end(),0);
    score_views(ch3,rel_vs,ids,scores);
    return true;
}

bool image_info::run_aux_heads(const cube_features& feat,int rot_idx,image_info_result& out) const
{
    tipl::par_for_guard guard;
    tipl::ml3d::network net(aux_arch_,3);
    net.init_image({32,32,32});
    net.allocate_param(const_cast<float*>(aux_weights_.data()),false);

    std::vector<float> rot_buf(3*32768,0.0f),cur(102),next;
    std::array<float,3> rv = feat.rel_vs;
    rotate_cube_and_vs(feat.ch3,rv,rot_idx,rot_buf);
    net.forward(rot_buf.data(),nullptr);

    for(int c = 0;c < 48;++c)
    {
        const float* src = net.out+size_t(c)*64;
        float sum = 0.0f,mx = src[0];
        for(int i = 0;i < 64;++i)
        {
            sum += src[i];
            mx = std::max(mx,src[i]);
        }
        cur[size_t(c)] = sum/64.0f;
        cur[size_t(48+c)] = mx;
    }
    for(int i = 0;i < 6;++i)
        cur[size_t(96+i)] = (feat.scalars[size_t(i)]-sc_mu_[size_t(i)])/std::max(1e-5f,sc_sd_[size_t(i)]);

    run_mlp(aux_mlp_,cur,next);
    const size_t n_sp = species_labels_.size(),n_mod = modality_labels_.size();
    softmax_vec(cur.data(),out.species_probs.data(),int(n_sp),temp_sp_);
    out.scale_10x_prob = 1.0f/(1.0f+std::exp(-cur[n_sp]));
    softmax_vec(cur.data()+n_sp+1,out.modality_probs.data(),int(n_mod),temp_mod_);
    out.brain_only_prob = 1.0f/(1.0f+std::exp(-cur[n_sp+1+n_mod]));
    return true;
}

bool image_info::analyze_cube(const cube_features& feat,image_info_result& out,orient_mode mode) const
{
    if(!is_loaded_)
        return error_msg = "image_info model is not loaded",false;
    out = image_info_result();
    out.thin_slab = feat.thin_slab;
    out.fov_truncated = feat.fov_truncated;

    // detect LR bilateral symmetry axis (single centroid sweep + single-pass double NCC/Dice)
    {
        const float* E = feat.ch3.data()+32768;
        const float* M = feat.ch3.data()+2*32768;
        double csum[3] = {0.0,0.0,0.0},ccnt = 0.0;
        for(int z = 0;z < 32;++z)
            for(int y = 0;y < 32;++y)
                for(int x = 0;x < 32;++x)
                    if(M[size_t(z*1024+y*32+x)] > 0.5f)
                        csum[0] += x,csum[1] += y,csum[2] += z,ccnt += 1.0;

        std::array<float,3> sym{};
        for(int ax = 0;ax < 3;++ax)
        {
            const float c0 = ccnt > 0.0 ? float(csum[ax]/ccnt) : 15.5f;
            const int f0 = int(std::floor(c0)),c1 = int(std::ceil(c0));
            std::vector<int> mids;
            for(int m : {f0-2,f0-1,f0,c1,c1+1,c1+2})
            {
                m = std::clamp(m,2,29);
                if(std::find(mids.begin(),mids.end(),m) == mids.end())
                    mids.push_back(m);
            }
            float best = -1.0f;
            for(int mid : mids)
            {
                const int w = std::min(mid,31-mid);
                if(w < 3)
                    continue;
                double sum_a = 0.0,sum_b = 0.0,sum_aa = 0.0,sum_bb = 0.0,sum_ab = 0.0,inter = 0.0,sum_m = 0.0;
                int ov = 0;
                for(int z = 0;z < 32;++z)
                    for(int y = 0;y < 32;++y)
                        for(int x = 0;x < 32;++x)
                        {
                            const int c = ax == 0 ? x : (ax == 1 ? y : z);
                            if(c < mid-w || c >= mid)
                                continue;
                            const int mc = 2*mid-c;
                            const size_t i1 = size_t(z*1024+y*32+x);
                            const size_t i2 = size_t((ax == 2 ? mc : z)*1024+(ax == 1 ? mc : y)*32+(ax == 0 ? mc : x));
                            const bool ma = M[i1] > 0.5f,mb = M[i2] > 0.5f;
                            sum_m += double(ma ? 1 : 0)+double(mb ? 1 : 0);
                            if(ma && mb)
                                inter += 1.0;
                            if(ma || mb)
                            {
                                const double a = E[i1],b = E[i2];
                                sum_a += a; sum_b += b;
                                sum_aa += a*a; sum_bb += b*b; sum_ab += a*b;
                                ++ov;
                            }
                        }
                if(ov < 20)
                    continue;
                const double inv_ov = 1.0/double(ov);
                const double num = sum_ab-sum_a*sum_b*inv_ov;
                const double den = std::sqrt(std::max(0.0,sum_aa-sum_a*sum_a*inv_ov)*std::max(0.0,sum_bb-sum_b*sum_b*inv_ov));
                best = std::max(best,0.60f*(den > 1e-6 ? float(num/den) : 0.0f)+0.40f*float(2.0*inter/std::max(1.0,sum_m)));
            }
            sym[size_t(ax)] = std::max(0.0f,best);
        }
        out.lr_axis = int(std::distance(sym.begin(),std::max_element(sym.begin(),sym.end())));
        auto s = sym;
        std::sort(s.begin(),s.end());
        out.lr_conf = std::clamp((s[2]-s[1])/0.25f,0.0f,1.0f);
    }

    std::array<float,24> logits;
    logits.fill(std::numeric_limits<float>::quiet_NaN());
    auto finalize = [&](const std::vector<int>& ids)
    {
        std::vector<float> l(ids.size()),p(ids.size());
        for(size_t k = 0;k < ids.size();++k)
            l[k] = logits[size_t(ids[k])];
        softmax_vec(l.data(),p.data(),int(l.size()),temp_ori_);
        int b1 = 0,b2 = -1;
        for(size_t k = 1;k < p.size();++k)
        {
            if(p[k] > p[size_t(b1)])
            {
                b2 = b1;
                b1 = int(k);
            }
            else if(b2 < 0 || p[k] > p[size_t(b2)])
                b2 = int(k);
        }
        out.rot_idx = ids[size_t(b1)];
        out.orientation_conf = p[size_t(b1)];
        out.orientation_margin = out.orientation_conf-(b2 >= 0 ? p[size_t(b2)] : 0.0f);
    };
    auto complete_24 = [&](void)
    {
        std::vector<int> rem,all(24);
        std::iota(all.begin(),all.end(),0);
        for(int r : all)
            if(std::isnan(logits[size_t(r)]))
                rem.push_back(r);
        score_views(feat.ch3,feat.rel_vs,rem,logits);
        finalize(all);
        // gate auto_apply strictly on calibrated 24-way probabilities
        out.auto_apply = (out.orientation_conf >= gate_thresholds_[0]) &&
                         (out.orientation_margin >= gate_thresholds_[1]);
    };

    if(mode != full_24 && out.lr_axis >= 0 && out.lr_conf >= gate_thresholds_[2])
    {
        std::vector<int> ids8;
        for(int r = 0;r < 24;++r)
            if(r/8 == out.lr_axis)
                ids8.push_back(r);
        score_views(feat.ch3,feat.rel_vs,ids8,logits);
        finalize(ids8);
        if(out.orientation_margin < gate_thresholds_[1])
            complete_24();
    }
    else
        complete_24();

    if(!run_aux_heads(feat,out.rot_idx,out))
        return false;
    // animal_24: keep 8-view for human scans; complete remaining 16 views only for animals
    if(mode == animal_24 && std::any_of(logits.begin(),logits.end(),[](float v){return std::isnan(v);}))
    {
        const auto it = std::max_element(out.species_probs.begin(),out.species_probs.begin()+species_labels_.size());
        const size_t sp_idx = size_t(std::distance(out.species_probs.begin(),it));
        if(!tipl::begins_with(species_labels_[sp_idx],"human"))
        {
            const int prev_rot = out.rot_idx;
            complete_24();
            if(out.rot_idx != prev_rot && !run_aux_heads(feat,out.rot_idx,out))
                return false;
        }
    }
    out.species_ood = *std::max_element(out.species_probs.begin(),out.species_probs.begin()+species_labels_.size()) < gate_thresholds_[3];
    return true;
}

std::string image_info::format_result(const image_info_result& r,bool json) const
{
    auto fmt_probs = [&](const std::vector<std::string>& labels,const float* p,size_t n)
    {
        std::ostringstream os;
        os << std::fixed << std::setprecision(json ? 4 : 3);
        if(json) os << '{';
        for(size_t i = 0;i < n;++i)
        {
            if(i) os << ',';
            const std::string lbl = i < labels.size() ? labels[i] : std::to_string(i);
            if(json) os << '"' << lbl << "\":" << p[i];
            else os << lbl << ':' << p[i];
        }
        if(json) os << '}';
        return os.str();
    };
    auto argmax_lbl = [](const float* p,size_t n,const std::vector<std::string>& labels)
    {
        const size_t id = size_t(std::distance(p,std::max_element(p,p+n)));
        return id < labels.size() ? labels[id] : std::to_string(id);
    };
    const std::string cmd_s = orientation_cmd(r.rot_idx);
    const std::string sp = argmax_lbl(r.species_probs.data(),species_labels_.size(),species_labels_);
    const std::string mod = argmax_lbl(r.modality_probs.data(),modality_labels_.size(),modality_labels_);
    std::ostringstream out;
    out << std::fixed << std::setprecision(json ? 4 : 3);
    if(json)
        out << "{\"rot_idx\":" << r.rot_idx
            << ",\"orientation_cmd\":\"" << cmd_s << '"'
            << ",\"orientation_conf\":" << r.orientation_conf
            << ",\"orientation_margin\":" << r.orientation_margin
            << ",\"auto_apply\":" << (r.auto_apply ? "true" : "false")
            << ",\"needs_visual_qc\":" << (r.needs_visual_qc() ? "true" : "false")
            << ",\"lr_axis\":" << r.lr_axis
            << ",\"lr_conf\":" << r.lr_conf
            << ",\"species\":\"" << sp << '"'
            << ",\"species_probs\":" << fmt_probs(species_labels_,r.species_probs.data(),species_labels_.size())
            << ",\"scale_10x_prob\":" << r.scale_10x_prob
            << ",\"species_ood\":" << (r.species_ood ? "true" : "false")
            << ",\"modality\":\"" << mod << '"'
            << ",\"modality_probs\":" << fmt_probs(modality_labels_,r.modality_probs.data(),modality_labels_.size())
            << ",\"brain_only_prob\":" << r.brain_only_prob
            << ",\"fov_truncated\":" << (r.fov_truncated ? "true" : "false")
            << ",\"thin_slab\":" << (r.thin_slab ? "true" : "false")
            << '}';
    else
        out << "info_orientation=LPS_rot_idx:" << r.rot_idx << (r.rot_idx == 3 ? "(I)" : "") << '\n'
            << "info_orientation_cmd=" << cmd_s << '\n'
            << "info_orientation_conf=" << r.orientation_conf << '\n'
            << "info_orientation_margin=" << r.orientation_margin << '\n'
            << "info_orientation_auto_apply=" << (r.auto_apply ? 1 : 0) << '\n'
            << "info_needs_visual_qc=" << (r.needs_visual_qc() ? 1 : 0) << '\n'
            << "info_lr_axis=" << r.lr_axis << "(conf=" << r.lr_conf << ")\n"
            << "info_species=" << sp << '\n'
            << "info_species_probs=" << fmt_probs(species_labels_,r.species_probs.data(),species_labels_.size()) << '\n'
            << "info_scale_10x_prob=" << r.scale_10x_prob << '\n'
            << "info_species_ood=" << (r.species_ood ? 1 : 0) << '\n'
            << "info_modality=" << mod << '\n'
            << "info_modality_probs=" << fmt_probs(modality_labels_,r.modality_probs.data(),modality_labels_.size()) << '\n'
            << "info_brain_only_prob=" << r.brain_only_prob << '\n'
            << "info_fov_truncated=" << (r.fov_truncated ? 1 : 0) << '\n'
            << "info_thin_slab=" << (r.thin_slab ? 1 : 0);
    return out.str();
}

const image_info* image_info::default_model(std::string& error_msg)
{
    static std::mutex mtx;
    static image_info engine;
    static std::string load_err;
    std::lock_guard<std::mutex> lock(mtx);
    if(engine.loaded())
        return &engine;
    if(!load_err.empty())
        return error_msg = load_err,nullptr;
    auto path = download_model("image_info_v1",load_err);
    if(path.empty() || !engine.load_model<tipl::io::gz_mat_read>(path))
    {
        if(!path.empty())
            load_err = engine.error_msg;
        return error_msg = load_err,nullptr;
    }
    return &engine;
}

size_t image_info::detect_species_cube(const cube_features& feat,image_info_result* out,orient_mode mode)
{
    std::string err;
    const image_info* model = default_model(err);
    image_info_result local;
    image_info_result& res = out ? *out : local;
    if(!model || !model->analyze_cube(feat,res,mode))
    {
        tipl::warning() << "image_info species detection skipped: " << (model ? model->error_msg : err);
        return 0;
    }
    const auto it = std::max_element(res.species_probs.begin(),res.species_probs.begin()+model->species_labels_.size());
    const size_t idx = size_t(std::distance(res.species_probs.begin(),it));
    const std::string& sp = model->species_labels_[idx];
    tipl::out() << "detected species: " << sp << " (conf=" << *it << ")";
    for(size_t i = 0;i < template_name_list.size();++i)
        if(template_name_list[i] == sp)
            return i;
    return 0;
}
#endif // __CUDACC__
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

            const auto parts = tipl::split(param1,'\n');
            if(parts.empty() || parts[0].empty())
                return error_msg = "missing model for brain_bias_correction",result = false,void();
            const double scalp_scale = parts.size() > 1 && !parts[1].empty() ? std::stod(parts[1]) : 0.5;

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
            const bool model_ok = std::filesystem::is_regular_file(parts[0]) ?
                unet.load_model<tipl::io::gz_mat_read>(parts[0]) :
                download_unet_model(unet,std::filesystem::path(parts[0]).stem().string());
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
                out[idx] = uint8_t(std::clamp(std::round(v),0.0,255.0));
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
            if(cmd == "image_info" || cmd == "auto_reorient")
            {
                if(var_image.dim4 > 1)
                    return tipl::error() << cmd << " does not support 4D images",1;
                const std::string model_name = po.get("model","image_info_v1");
                image_info custom_engine;
                const image_info* info_engine = nullptr;
                if(model_name == "image_info_v1")
                {
                    std::string err;
                    if(!(info_engine = image_info::default_model(err)))
                        return tipl::error() << err,1;
                }
                else
                {
                    auto path = download_model(model_name,custom_engine.error_msg);
                    if(path.empty() || !custom_engine.load_model<tipl::io::gz_mat_read>(path))
                        return tipl::error() << custom_engine.error_msg,1;
                    info_engine = &custom_engine;
                }
                image_info_result res;
                if(!var_image.apply([&](auto& I){return info_engine->analyze(I,var_image.vs,res,cmd == "auto_reorient" ? image_info::full_24 : image_info::fast_8);}))
                    return tipl::error() << info_engine->error_msg,1;
                tipl::out() << info_engine->format_result(res,cmd == "image_info" && param == "json");
                if(cmd == "auto_reorient")
                {
                    const auto ops = image_info::orientation_cmd(res.rot_idx);
                    const bool do_apply = res.auto_apply || param == "force";
                    if(do_apply && !ops.empty())
                    {
                        for(const auto& op : tipl::split(ops,'+'))
                            if(!var_image.command(op,""))
                                return tipl::error() << var_image.error_msg,1;
                        if(!var_image.command("reset_srow",""))
                            return tipl::error() << var_image.error_msg,1;
                    }
                    tipl::out() << "auto_reorient=" << (do_apply ? "applied(" : "flagged(") << (ops.empty() ? "identity" : ops) << ")";
                }
                continue;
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



