// voice_clone.cpp — LongCat-AudioDiT-3.5B voice cloning, full C++ pipeline.
// C++23 | LibTorch | AVX512 CPU inference
//
// Daily use:  voc_main.exe exported_models/longcat_3.5b audio_text/voices/<profile>

#include <torch/torch.h>
#include <torch/script.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>
#include <torch/csrc/inductor/aoti_runner/model_container_runner_cpu.h>
#include <sentencepiece_processor.h>
#include <windows.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <print>
#include <ranges>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::high_resolution_clock;

constexpr double kFrameSec = 2048.0 / 24000.0;
constexpr int    kSR      = 24000;
constexpr int64_t kLDim   = 64;
constexpr int64_t kTDim   = 768;
constexpr double kZhRate  = 0.21;

struct CliArgs {
    std::string models, work, out_wav;
    int         steps  = 32;
    float       cfg    = 4.0f;
    std::string method = "apg";
    std::string enc    = "vae_encoder.pt";
    std::string text_file;
};

// ---- encoding ----
static std::string to_gbk(const std::string& utf8) {
    if (utf8.empty()) return "";
    int wlen = MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), (int)utf8.size(), NULL, 0);
    std::wstring wide(wlen, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), (int)utf8.size(), &wide[0], wlen);
    int glen = WideCharToMultiByte(936, 0, wide.c_str(), wlen, NULL, 0, NULL, NULL);
    std::string gbk(glen, '\0');
    WideCharToMultiByte(936, 0, wide.c_str(), wlen, &gbk[0], glen, NULL, NULL);
    return gbk;
}
static std::string from_gbk(const std::string& gbk) {
    if (gbk.empty()) return "";
    int wlen = MultiByteToWideChar(936, 0, gbk.c_str(), (int)gbk.size(), NULL, 0);
    std::wstring wide(wlen, L'\0');
    MultiByteToWideChar(936, 0, gbk.c_str(), (int)gbk.size(), &wide[0], wlen);
    int ulen = WideCharToMultiByte(CP_UTF8, 0, wide.c_str(), wlen, NULL, 0, NULL, NULL);
    std::string utf8(ulen, '\0');
    WideCharToMultiByte(CP_UTF8, 0, wide.c_str(), wlen, &utf8[0], ulen, NULL, NULL);
    return utf8;
}

// ---- paths ----
static std::string exe_dir() {
    char buf[MAX_PATH];
    DWORD len = GetModuleFileNameA(NULL, buf, MAX_PATH);
    if (len == 0 || len == MAX_PATH) throw std::runtime_error("GetModuleFileNameA failed");
    return std::string(buf, len).substr(0, std::string(buf, len).find_last_of("\\/"));
}
static std::string resolve_dir(const std::string& d) {
    std::error_code ec;
    auto ad = fs::absolute(d, ec);
    if (!ec && fs::exists(ad)) return ad.string();
    // walk up from the exe dir looking for the relative path (up to 5 levels)
    auto base = fs::path(exe_dir()).parent_path();
    for (int i = 0; i < 5; i++) {
        auto alt = fs::absolute(base / d, ec);
        if (!ec && fs::exists(alt)) return alt.string();
        base = base.parent_path();
    }
    return ad.string();
}

// ---- text ----
static bool is_space(char c) { return c==' '||c=='\t'||c=='\n'||c=='\r'||c=='\f'||c=='\v'; }
static std::string strip(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && is_space(s[a])) a++;
    while (b > a && is_space(s[b-1])) b--;
    return s.substr(a, b-a);
}
static std::string read_text_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + path);
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (s.size() >= 3 && (unsigned char)s[0]==0xEF && (unsigned char)s[1]==0xBB && (unsigned char)s[2]==0xBF) s=s.substr(3);
    int cjk=0, total=0;
    for (size_t i=0; i<s.size(); ) {
        unsigned char c=s[i];
        if (c<0x80) { i++; total++; continue; }
        if (c<0xC2||c>=0xF5) { s=from_gbk(s); break; }
        int len=(c>=0xF0)?4:(c>=0xE0)?3:2;
        if (i+len>s.size()) { s=from_gbk(s); break; }
        for (int j=1; j<len; j++) if ((s[i+j]&0xC0)!=0x80) { s=from_gbk(s); goto done_valid; }
        uint32_t cp=0;
        if (len==2) cp=((c&0x1F)<<6)|(s[i+1]&0x3F);
        else if (len==3) cp=((c&0x0F)<<12)|((s[i+1]&0x3F)<<6)|(s[i+2]&0x3F);
        else cp=((c&0x07)<<18)|((s[i+1]&0x3F)<<12)|((s[i+2]&0x3F)<<6)|(s[i+3]&0x3F);
        if (cp<0x80||(cp>=0xD800&&cp<=0xDFFF)||cp>0x10FFFF) { s=from_gbk(s); break; }
        if (cp>=0x4E00 && cp<=0x9FFF) cjk++;
        total++; i+=len;
    }
    done_valid:; return s;
}

static std::string normalize_text(const std::string& in) {
    std::string out; out.reserve(in.size());
    for (size_t i=0; i<in.size();) {
        unsigned char c=in[i];
        if (c==0xE2 && i+2<in.size() && (unsigned char)in[i+1]==0x80) {
            unsigned char q=in[i+2];
            if (q==0x98||q==0x99||q==0x9C||q==0x9D) { out+=' '; i+=3; continue; }
            if (q==0x8A||q==0x8B) { i+=3; out+=' '; continue; }
        }
        if (c==0xEF && i+2<in.size() && (unsigned char)in[i+1]==0xBC) {
            if ((unsigned char)in[i+2]==0x88||(unsigned char)in[i+2]==0x89) { i+=3; out+=' '; continue; }
        }
        if (c==0xE3 && i+2<in.size() && (unsigned char)in[i+1]==0x80) {
            if ((unsigned char)in[i+2]==0x90||(unsigned char)in[i+2]==0x91) { i+=3; out+=' '; continue; }
        }
        if (c=='"') { out+=' '; i++; continue; }
        if (is_space((char)c)) { out+=' '; i++; while(i<in.size()&&is_space(in[i]))i++; continue; }
        if (c<0x80 && c>='A' && c<='Z') c+=32;
        out+=(char)c; i++;
    }
    return out;
}

// ---- UTF-8 helpers ----
static uint32_t next_cp(const std::string& s, size_t& i) {
    unsigned char c=s[i];
    if (c<0x80) { i++; return c; }
    if ((c&0xE0)==0xC0) { auto cp=(c&0x1F); cp=(cp<<6)|((unsigned char)s[i+1]&0x3F); i+=2; return cp; }
    if ((c&0xF0)==0xE0) { auto cp=(c&0x0F); cp=(cp<<6)|((unsigned char)s[i+1]&0x3F); cp=(cp<<6)|((unsigned char)s[i+2]&0x3F); i+=3; return cp; }
    auto cp=(c&0x07); cp=(cp<<6)|((unsigned char)s[i+1]&0x3F); cp=(cp<<6)|((unsigned char)s[i+2]&0x3F); cp=(cp<<6)|((unsigned char)s[i+3]&0x3F); i+=4; return cp;
}
static int64_t count_utf8_chars(const std::string& s) { int64_t n=0; size_t i=0; while(i<s.size()) { next_cp(s,i); n++; } return n; }
static double ms_since(Clock::time_point t0) { return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-t0).count()/1000.0; }

// ---- duration ----
static double approx_dur(const std::string& text, double max_dur) {
    int64_t zh=0, en=0, other=0; size_t i=0;
    while (i<text.size()) {
        uint32_t cp=next_cp(text,i);
        if (cp==' '||cp=='\t'||cp=='\n'||cp=='\r'||cp=='\f'||cp=='\v') continue;
        if (cp>=0x4E00 && cp<=0x9FFF) zh++; else if ((cp>='a'&&cp<='z')||(cp>='A'&&cp<='Z')) en++; else other++;
    }
    if (zh>en) zh+=other; else en+=other;
    double d=zh*kZhRate+en*0.082;
    return d<max_dur?d:max_dur;
}

// ---- chunking ----
static std::vector<std::string> split_text_chunks(
    sentencepiece::SentencePieceProcessor& sp,
    const std::string& prompt_text, const std::string& gen_text,
    int64_t TL, int64_t max_chars) {
    auto full_ids = sp.EncodeAsIds(prompt_text+" "+gen_text);
    if ((int64_t)full_ids.size()+1<=TL && (max_chars==0||count_utf8_chars(gen_text)<=max_chars))
        return {gen_text};
    auto prompt_ids = sp.EncodeAsIds(prompt_text+" ");
    int64_t prompt_size = (int64_t)prompt_ids.size();
    std::vector<std::string> sentences; std::string cur;
    for (size_t i=0; i<gen_text.size(); ) {
        size_t start=i; uint32_t cp=next_cp(gen_text,i); cur.append(gen_text,start,i-start);
        bool delim=(cp==0x3002||cp==0xFF01||cp==0xFF1F||cp==0xFF1B||cp=='~'||cp=='.'||cp=='!'||cp=='?');
        if (delim) { sentences.push_back(cur); cur.clear(); }
    }
    if (!cur.empty()) sentences.push_back(cur);
    std::vector<std::string> chunks; std::string chunk; int64_t c_tok=0, c_chr=0;
    for (auto& s : sentences) {
        auto s_ids=sp.EncodeAsIds(s); int64_t st=(int64_t)s_ids.size(), sc=count_utf8_chars(s);
        if ((prompt_size+c_tok+st+1<=TL) && (max_chars==0||c_chr+sc<=max_chars)) { chunk+=s; c_tok+=st; c_chr+=sc; }
        else {
            if (!chunk.empty()) { chunks.push_back(chunk); chunk.clear(); c_tok=0; c_chr=0; }
            if (prompt_size+st+1<=TL) { chunk=s; c_tok=st; c_chr=sc; }
            else { std::println(stderr,"  [warn] sentence too long ({} tokens) for TL={}, will be truncated",st,TL); chunk=s; c_tok=st; c_chr=sc; }
        }
    }
    if (!chunk.empty()) chunks.push_back(chunk);
    return chunks;
}

// ---- trim + WAV ----
static int64_t trim_tail(const float* x, int64_t n, int sr) {
    const int win=sr/100; int64_t nw=n/win; if (nw<10) return n;
    std::vector<float> rms(nw); float mx=0;
    for (int64_t i=0; i<nw; i++) { double s=0; for(int j=0;j<win;j++) s+=(double)x[i*win+j]*x[i*win+j]; rms[i]=(float)std::sqrt(s/win); if (rms[i]>mx) mx=rms[i]; }
    float thr=std::max(1e-4f,0.02f*mx); int64_t last=nw-1;
    while (last>0 && rms[last]<thr) last--;
    int64_t end=(last+1)*win+(int64_t)(0.3*sr);
    return end<n?end:n;
}
static void write_wav(const std::string& path, const float* data, int64_t n, int sr) {
    std::ofstream f(path,std::ios::binary); if (!f) throw std::runtime_error("cannot write "+path);
    auto w32=[&](auto v){f.write((const char*)&v,4);}; auto w16=[&](auto v){f.write((const char*)&v,2);};
    uint32_t db=(uint32_t)(n*2); f.write("RIFF",4); w32(36+db); f.write("WAVE",4);
    f.write("fmt ",4); w32(16); w16(1); w16(1); w32((uint32_t)sr); w32((uint32_t)(sr*2)); w16(2); w16(16);
    f.write("data",4); w32(db);
    std::vector<int16_t> buf((size_t)n);
    for (int64_t i=0; i<n; i++) buf[i]=(int16_t)std::lrintf(std::clamp(data[i],-1.0f,1.0f)*32767.0f);
    f.write((const char*)buf.data(),(std::streamsize)n*2);
}

// ---- AOT ----
struct PkgInfo { std::string dir; int64_t LT,TL; };
static PkgInfo find_pkg(const std::string& models) {
    PkgInfo best{"",128,128}; int count=0;
    for (auto& e : fs::directory_iterator(models)) {
        if (!e.is_directory()) continue;
        auto name=e.path().filename().string();
        if (name.rfind("dit_lt",0)!=0||name.find("_pkg")==std::string::npos) continue;
        if (name.find("cuda")!=std::string::npos) continue; count++;
        if (fs::exists(e.path()/"shape.txt")) { std::ifstream f(e.path()/"shape.txt"); int64_t lt=128,tl=128; if(f>>lt>>tl&&best.dir.empty()){best.dir=e.path().string();best.LT=lt;best.TL=tl;} }
        if (best.dir.empty()) best.dir=e.path().string();
    }
    if (count>1) std::println(stderr,"  [warn] {} packages found; using {}",count,best.dir);
    if (!best.dir.empty()) return best;
    throw std::runtime_error("no dit_lt*_pkg under "+models);
}

struct DitRunner {
    std::unique_ptr<torch::inductor::AOTIModelPackageLoader> pkg;
    std::unique_ptr<torch::inductor::AOTIModelContainerRunnerCpu> cpu;
    bool use_8_args=false;
    std::vector<at::Tensor> run(const std::vector<at::Tensor>& a) { return pkg?pkg->run(a):cpu->run(a); }
};

static std::unique_ptr<DitRunner> load_dit(const std::string& pkgdir, torch::Tensor& tl_t, torch::Tensor& mask_t, torch::Tensor& cm_t) {
    auto r=std::make_unique<DitRunner>();
    try { r->pkg=std::make_unique<torch::inductor::AOTIModelPackageLoader>(pkgdir); std::print(" (package-dir mode)"); }
    catch (const std::exception& e) {
        std::println("\n   package-dir mode failed: {}",e.what());
        std::print("   trying direct .pyd + weights.blob ...");
        std::string pyd,blob;
        for (auto& d : fs::recursive_directory_iterator(pkgdir)) {
            if (d.path().extension()==".pyd") pyd=d.path().string();
            else if (d.path().extension()==".blob"||d.path().filename().string().find("weights")!=std::string::npos)
                if (fs::file_size(d.path())>100*1024*1024) blob=d.path().string();
        }
        if (pyd.empty()) throw std::runtime_error("no .pyd under "+pkgdir);
        std::println("\n   pyd:  {}",pyd);
        r->cpu=std::make_unique<torch::inductor::AOTIModelContainerRunnerCpu>(pyd,0,false);
        if (!blob.empty()) { r->cpu->update_constant_buffer_from_blob(blob); r->cpu->swap_constant_buffer(); }
    }
    try { r->run({torch::randn({1,1,kLDim}),torch::randn({1,1,kTDim}),tl_t,torch::full({1},0.0f),mask_t,cm_t,torch::empty({0}),torch::zeros({1,1,kLDim})}); r->use_8_args=true; }
    catch (const std::exception&) { r->use_8_args=false; }
    return r;
}

// ---- ODE per chunk ----
static torch::Tensor process_chunk(
    sentencepiece::SentencePieceProcessor& sp, const std::string& chunk, const std::string& prompt_text,
    const torch::Tensor& prompt_lat, int64_t Tp, double prompt_time, int64_t LT, int64_t TL, int64_t LDIM,
    const torch::Tensor& prompt_noise, torch::jit::Module& te_mod, torch::jit::Module& vd_mod,
    DitRunner& dit, torch::Tensor& tl_t, torch::Tensor& mask_t, torch::Tensor& cm_t,
    int steps, float cfg, const std::string& method) {

    auto t0=Clock::now();
    std::string txt=prompt_text+" "+chunk;
    auto v=sp.EncodeAsIds(txt); v.push_back(1);
    int64_t TLEN=std::min<int64_t>((int64_t)v.size(),TL);
    auto ids=torch::zeros({1,TL},torch::kLong), amask=torch::zeros({1,TL},torch::kBool);
    auto idp=ids.data_ptr<int64_t>();
    auto mp=amask.data_ptr<bool>();
    for (int64_t i=0; i<TLEN; i++) { idp[i]=v[i]; mp[i]=true; }
    tl_t=torch::tensor({TLEN},torch::kLong);

    double max_gen=(double)(LT-Tp)*kFrameSec;
    double dur=approx_dur(chunk,max_gen), apd=approx_dur(prompt_text,max_gen);
    double ratio=std::min(1.5,std::max(1.0,prompt_time/apd));
    dur=std::min(dur*ratio,max_gen);
    int64_t GEN=std::max<int64_t>(1,(int64_t)(dur/kFrameSec));
    std::println("  tokenize: TLEN={} GEN={} ({:.0f}ms)",TLEN,GEN,ms_since(t0));

    t0=Clock::now(); auto emb=te_mod.forward({ids,amask}).toTensor().contiguous(); auto embz=torch::zeros_like(emb);
    std::println("  text enc ({:.0f}ms)",ms_since(t0));

    auto lc=torch::zeros({1,LT,LDIM}); lc.slice(1,0,Tp).copy_(prompt_lat); auto lc0=torch::zeros_like(lc);
    mask_t=torch::zeros({1,LT},torch::kBool); mask_t.slice(1,0,Tp+GEN).fill_(true); cm_t=amask;

    std::println("  ODE {} steps ...",steps-1);
    auto y0=torch::randn({1,LT,LDIM}); auto x=y0.clone(); torch::Tensor runavg; float dt=1.0f/(steps-1);
    for (int i=0; i<steps-1; i++) {
        t0=Clock::now(); float tv=(float)i/(steps-1); auto tt=torch::full({1},tv);
        x.slice(1,0,Tp).copy_(prompt_noise*(1.0f-tv)+lc.slice(1,0,Tp)*tv);
        std::vector<at::Tensor> ca={x,emb,tl_t,tt,mask_t,cm_t,lc}, na={x,embz,tl_t,tt,mask_t,cm_t,lc0};
        if (dit.use_8_args) { ca.insert(ca.begin()+6,torch::empty({0})); na.insert(na.begin()+6,torch::empty({0})); }
        auto pred=dit.run(ca)[0]; x.slice(1,0,Tp).zero_(); auto nullp=dit.run(na)[0];
        torch::Tensor vv;
        if (method=="apg") {
            auto xs=x.slice(1,Tp,Tp+GEN), ps=xs+(1.0f-tv)*pred.slice(1,Tp,Tp+GEN), ns=xs+(1.0f-tv)*nullp.slice(1,Tp,Tp+GEN);
            auto diff=ps-ns; if (!runavg.defined()) runavg=torch::zeros_like(diff); runavg=diff+(-0.3f)*runavg; diff=runavg;
            auto v0=diff.to(torch::kDouble), v1=ps.to(torch::kDouble), nrm=v1.pow(2).sum({1,2},true).sqrt();
            v1=v1/torch::clamp_min(nrm,1e-12); auto par=(v0*v1).sum({1,2},true)*v1, orth=v0-par;
            auto upd=(orth+0.5*par).to(torch::kFloat), guided=ps+cfg*upd, out=(guided-xs)/(1.0f-tv);
            vv=torch::zeros({1,LT,LDIM}); vv.slice(1,Tp,Tp+GEN).copy_(out);
        } else { vv=pred+(pred-nullp)*cfg; }
        x=x+vv*dt;
        if ((i+1)%10==0||i==steps-2) std::println("   step {}/{} ({:.4f}s)",i+1,steps-1,ms_since(t0)/1000.0);
    }
    t0=Clock::now();
    auto genlat=x.slice(1,Tp,Tp+GEN).permute({0,2,1}).contiguous(); auto wav=vd_mod.forward({genlat}).toTensor(); auto w1=wav[0][0].contiguous();
    int64_t cn=trim_tail(w1.data_ptr<float>(),w1.numel(),kSR);
    std::println("  vae dec wav{} trimmed={:.2f}s ({:.0f}ms)",wav.sizes(),(double)(w1.numel()-cn)/kSR,ms_since(t0));
    return cn>0?w1.slice(0,0,cn).contiguous():torch::Tensor{};
}

// ---- main ----
int main(int argc, char** argv) {
    std::println("=== LongCat Voice Clone (C++ / LibTorch {}) ===", TORCH_VERSION);

    CliArgs args;
    args.models = resolve_dir((argc>1)?argv[1]:"exported_models/longcat_3.5b");
    args.work   = resolve_dir((argc>2)?argv[2]:"");
    if (args.work.empty()) { std::println(stderr,"usage: voc_main.exe [models] <work> [out.wav] [steps] [cfg] [apg|cfg] [enc.pt] [text.txt]"); return 1; }
    if (argc>3) args.out_wav=argv[3];
    if (argc>4) args.steps=std::atoi(argv[4]);
    if (argc>5) args.cfg=(float)std::atof(argv[5]);
    if (argc>6) args.method=argv[6];
    if (argc>7) args.enc=argv[7];
    if (argc>8) args.text_file=argv[8];

    auto voice_name=fs::path(args.work).filename().string();
    if (voice_name.empty()||voice_name==".") voice_name="unknown";

    if (args.text_file.empty()) {
        auto root=fs::path(exe_dir()).parent_path();
        for (auto c : {root.parent_path().parent_path()/"input"/"input.txt",root.parent_path()/"input"/"input.txt",
                       root/"input"/"input.txt",fs::path("input/input.txt"),fs::path("input/out.txt")})
            if (fs::exists(c)) { args.text_file=c.string(); break; }
    }
    if (args.text_file.empty()) { std::println(stderr,"ERROR: no text file found"); return 1; }

    if (args.out_wav.empty())
        args.out_wav=(fs::path(exe_dir()).parent_path()/"output_audio"/(fs::path(args.text_file).stem().string()+"_"+voice_name+".wav")).string();
    else if (!fs::path(args.out_wav).is_absolute() && fs::exists((fs::path(exe_dir()).parent_path()/args.out_wav).parent_path()))
        args.out_wav=(fs::path(exe_dir()).parent_path()/args.out_wav).string();

    std::println("\n[0] === INPUTS ===");
    std::println("  models     = {}", fs::weakly_canonical(args.models).string());
    std::println("  work       = {}", fs::weakly_canonical(args.work).string());
    std::println("  text_file  = {}", fs::weakly_canonical(args.text_file).string());
    std::println("  output     = {}", fs::weakly_canonical(args.out_wav).string());
    std::println("  steps={}  cfg={}  method={}", args.steps, args.cfg, args.method);

    try {
        TORCH_CHECK(fs::exists(fs::path(args.work)/"profile.pt"), "profile.pt not found in {}", to_gbk(args.work));
        TORCH_CHECK(fs::exists(fs::path(args.work)/"source.txt"), "source.txt not found in {}", to_gbk(args.work));

        auto pack=torch::jit::load((fs::path(args.work)/"profile.pt").string());
        auto pwav=pack.attr("prompt_wav").toTensor();
        int64_t Tp=pack.attr("prompt_dur").toTensor().item<int64_t>();
        auto prompt_text=read_text_file((fs::path(args.work)/"source.txt").string());
        auto gen_text=normalize_text(strip(read_text_file(args.text_file)));

        std::println("  prompt_text = \"{}\"", to_gbk(prompt_text));
        std::println("  gen_text    = \"{}\"", to_gbk(gen_text));
        std::println("  prompt_dur  = {} frames ({:.1f}s)", Tp, Tp*kFrameSec);

        sentencepiece::SentencePieceProcessor sp;
        TORCH_CHECK(sp.Load((fs::path(args.models)/"umt5_spiece.model").string()).ok(),"failed to load spiece model");

        auto PKGI=find_pkg(args.models); int64_t LT=PKGI.LT, TL=PKGI.TL;
        std::println("  compiled: LT={} TL={}", LT, TL);

        int64_t max_chars=(int64_t)((double)(LT-Tp)*kFrameSec/kZhRate);
        auto chunks=split_text_chunks(sp, prompt_text, gen_text, TL, max_chars);
        if (chunks.size()>1) std::println("  [info] text split into {} chunks (max {} chars/chunk)", chunks.size(), max_chars);

        torch::manual_seed(1024); at::set_num_threads(std::thread::hardware_concurrency()); at::set_num_interop_threads(2);
        torch::NoGradGuard nograd;
        auto t0=Clock::now(); std::print("[1] loading models ...");
        auto te_mod=torch::jit::load((fs::path(args.models)/"text_encoder.pt").string()); te_mod.eval();
        auto ve_mod=torch::jit::load((fs::path(args.models)/args.enc).string()); ve_mod.eval();
        auto vd_mod=torch::jit::load((fs::path(args.models)/"vae_decoder.pt").string()); vd_mod.eval();
        std::println(" ({:.0f}ms)", ms_since(t0));

        t0=Clock::now(); std::print("[2] vae encode prompt ...");
        auto lat=ve_mod.forward({pwav}).toTensor().slice(2,0,-3);
        TORCH_CHECK(lat.size(2)==Tp,"prompt frames mismatch");
        auto prompt_lat=lat.permute({0,2,1}).contiguous();
        std::println(" latent{} ({:.0f}ms)", lat.sizes(), ms_since(t0));

        t0=Clock::now(); std::print("[3] AOT DiT: {} ...", PKGI.dir);
        torch::Tensor tl_t, mask_t, cm_t;
        auto dit=load_dit(PKGI.dir, tl_t, mask_t, cm_t);
        std::println(" OK ({:.1f}s)", ms_since(t0)/1000.0);

        double prompt_time=Tp*kFrameSec;
        auto y0=torch::randn({1,LT,kLDim}); auto prompt_noise=y0.slice(1,0,Tp).clone();
        std::vector<torch::Tensor> wav_segments;
        for (auto&& [ci_v, chunk] : std::views::enumerate(chunks)) {
            if (chunks.size()>1) std::println("\n--- chunk {}/{} ---", ci_v+1, chunks.size());
            auto seg=process_chunk(sp, chunk, prompt_text, prompt_lat, Tp, prompt_time, LT, TL, kLDim,
                                   prompt_noise, te_mod, vd_mod, *dit, tl_t, mask_t, cm_t, args.steps, args.cfg, args.method);
            if (seg.defined()) wav_segments.push_back(seg);
        }
        if (wav_segments.empty()) { std::println(stderr,"ERROR: all chunks trimmed to zero"); return 1; }
        auto w=(wav_segments.size()==1)?wav_segments[0]:torch::cat(wav_segments).contiguous();
        fs::create_directories(fs::path(args.out_wav).parent_path());
        write_wav(args.out_wav, w.data_ptr<float>(), w.numel(), kSR);
        std::println("[7] saved: {} ({:.1f}s)", args.out_wav, (double)w.numel()/kSR);
    } catch (const std::exception& e) { std::println(stderr,"\nERROR: {}", e.what()); return 1; }
    std::println("\nDone!");
}
