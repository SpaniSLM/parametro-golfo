// Iberia Marea. Supplement for matches discarded by the trigram ring.
// No training, no corpus positions in the result. See marea.cpp for the
// primary index. The only overlap possible is a repeated context and label.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
namespace fs = std::filesystem;
constexpr int V=16384, T=1000, K=128;
constexpr u32 POS=(1u<<29)-1;
constexpr u64 MASK=(u64(1)<<48)-1;
constexpr int W[]={10,12,16,22,32};

struct Entry {
    u64 key;
    u32 tags;
    bool operator<(const Entry& b) const {
        return key!=b.key ? key<b.key : tags<b.tags;
    }
};

inline bool signature(const u16* row,int j,Entry& out) {
    if(j<7 || row[j+1]<=1) return false;
    u64 key=0;
    for(int i=0;i<8;i++) {
        if(row[j-i]<=1) return false;
        key=(key*20011+row[j-i])&MASK;
    }
    out.key=(key<<14)|row[j+1];
    out.tags=0;
    int pos=8;
    for(int part=0;part<5;part++) {
        u32 v=0;
        for(;pos<W[part];pos++) {
            if(pos>j || row[j-pos]<=1) return true;
            v=(v*257+row[j-pos])&0x7fffffffu;
        }
        out.tags|=(1+v%63)<<(6*part);
    }
    return true;
}

template<class U>
void write(std::ofstream& f,const std::vector<U>& v) {
    if(!v.empty()) f.write(reinterpret_cast<const char*>(v.data()),std::streamsize(v.size()*sizeof(U)));
    if(!f) throw std::runtime_error("Cannot write supplementary index");
}

int main(int argc,char** argv) try {
    if(argc!=4) throw std::runtime_error("Usage: larga TOKENS.u16 ROWS OUT");
    const int rows=std::stoi(argv[2]);
    if(rows<=0 || rows>500000) throw std::runtime_error("Invalid training prefix");
    const fs::path dst(argv[3]);
    if(fs::exists(dst)) throw std::runtime_error("Use a new output directory");
    const auto t0=std::chrono::steady_clock::now();
    std::vector<u16> tokens(size_t(rows)*(T+1));
    std::ifstream src(argv[1],std::ios::binary);
    if(!src.read(reinterpret_cast<char*>(tokens.data()),std::streamsize(tokens.size()*sizeof(u16))))
        throw std::runtime_error("Short token file");
    for(auto x:tokens) if(x>=V) throw std::runtime_error("Token out of range");

    // Same exact trigram and chronological tie break as marea.cpp. Sorting
    // is for building the frozen inference index only.
    auto visit=[&](auto fn) {
        for(int i=0;i<rows;i++) {
            const u16* x=tokens.data()+size_t(i)*(T+1);
            for(int j=2;j<T;j++) if(x[j]>1 && x[j-1]>1 && x[j-2]>1) fn(x,i,j);
        }
    };
    std::vector<u32> first(V+1);
    visit([&](const u16* x,int,int j){ ++first[x[j]+1]; });
    for(int a=1;a<=V;a++) first[a]+=first[a-1];
    std::vector<u64> order(first[V]);
    auto next=first;
    visit([&](const u16* x,int i,int j) {
        order[next[x[j]]++]=(u64(x[j-1])<<43)|(u64(x[j-2])<<29)|u32(i*T+j);
    });
    std::vector<std::vector<Entry>> groups(V);
    std::vector<u32> excess(V),retained(V),distinct(V);
    #pragma omp parallel for schedule(dynamic,1)
    for(int a=0;a<V;a++) {
        u32 lo=first[a],stop=first[a+1];
        std::sort(order.begin()+lo,order.begin()+stop);
        while(lo<stop) {
            u32 hi=lo+1;
            while(hi<stop && (order[hi]>>29)==(order[lo]>>29)) ++hi;
            ++distinct[a];
            u32 keep=std::min<u32>(K,hi-lo);
            retained[a]+=keep;
            excess[a]+=hi-lo-keep;
            for(u32 at=lo;at<hi-keep;at++) {
                const u32 pos=u32(order[at]&POS);
                Entry entry{};
                if(signature(tokens.data()+size_t(pos/T)*(T+1),int(pos%T),entry))
                    groups[a].push_back(entry);
            }
            lo=hi;
        }
    }
    std::vector<u64>().swap(order);
    std::vector<u16>().swap(tokens);
    u32 dropped=0,primary=0,unique=0;
    for(int a=0;a<V;a++) {
        dropped+=excess[a];
        primary+=retained[a];
        unique+=distinct[a];
    }
    if(primary+dropped!=first[V]) throw std::runtime_error("Accounting error");

    // Stable ordering of keys and tags makes the result portable.
    constexpr int bins=4096, shift=62-12;
    std::array<u32,bins+1> starts{};
    for(const auto& g:groups) for(const auto& item:g) ++starts[1+(item.key>>shift)];
    for(int i=0;i<bins;i++) starts[i+1]+=starts[i];
    std::vector<Entry> sorted(starts[bins]);
    auto cursor=starts;
    for(auto& g:groups) {
        for(const auto& entry:g) sorted[cursor[entry.key>>shift]++]=entry;
        std::vector<Entry>().swap(g);
    }
    #pragma omp parallel for schedule(dynamic,1)
    for(int i=0;i<bins;i++) std::sort(sorted.begin()+starts[i],sorted.begin()+starts[i+1]);
    if(!std::is_sorted(sorted.begin(),sorted.end()) || sorted.size()>dropped)
        throw std::runtime_error("Ordering error");
    fs::create_directories(dst);
    std::ofstream keys(dst/"extra.i64",std::ios::binary),tags(dst/"tags.i32",std::ios::binary);
    for(int i=0;i<bins;i++) {
        std::vector<u64> ix;
        std::vector<u32> attr;
        for(u32 j=starts[i];j<starts[i+1];j++) {
            ix.push_back(sorted[j].key);
            attr.push_back(sorted[j].tags);
        }
        write(keys,ix);
        write(tags,attr);
    }
    keys.close(); tags.close();
    if(!keys || !tags) throw std::runtime_error("Index write failed");
    std::ofstream report(dst/"archive.json");
    report<<"{\"version\":1,\"rows\":"<<rows<<",\"groups\":"<<unique
          <<",\"primary\":"<<primary<<",\"dropped\":"<<dropped
          <<",\"extra\":"<<sorted.size()<<"}\n";
    report.close();
    if(!report) throw std::runtime_error("Report write failed");
    std::cout<<rows<<" rows, "<<primary<<" recent, "<<dropped<<" older, "
             <<sorted.size()<<" long in "
             <<std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count()
             <<" s\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
