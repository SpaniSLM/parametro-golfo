// Iberia Marea. Shorter matches in the part discarded by the trigram ring.
// The primary table and long-match table remain untouched.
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

struct Bucket {
    u64 key;
    std::vector<u64> values;
};

inline u64 pack_short(const u16* row,int j) {
    u64 form=(u64(row[j-3])<<49)|(u64(row[j-4])<<35)|row[j+1];
    if(j>=5 && row[j-5]>1) {
        form|=u64(row[j-5])<<21;
        if(j>=6 && row[j-6]>1) form|=u64(1+row[j-6]%127)<<14;
    }
    return form;
}

template<class U>
void write(std::ofstream& f,const std::vector<U>& v) {
    if(!v.empty()) f.write(reinterpret_cast<const char*>(v.data()),std::streamsize(v.size()*sizeof(U)));
    if(!f) throw std::runtime_error("Cannot write backoff index");
}

int main(int argc,char** argv) try {
    if(argc!=4) throw std::runtime_error("Usage: respaldo TOKENS.u16 ROWS OUT");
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
    std::vector<std::vector<Bucket>> groups(V);
    std::vector<u32> excess(V),retained(V),distinct(V);
    #pragma omp parallel for schedule(dynamic,1)
    for(int a=0;a<V;a++) {
        u32 lo=first[a],stop=first[a+1];
        std::sort(order.begin()+lo,order.begin()+stop);
        while(lo<stop) {
            u32 hi=lo+1;
            const auto code=order[lo]>>29;
            while(hi<stop && (order[hi]>>29)==code) ++hi;
            ++distinct[a];
            u32 keep=std::min<u32>(K,hi-lo);
            retained[a]+=keep;
            excess[a]+=hi-lo-keep;
            if(hi-lo>keep) {
                Bucket group{(u64(a)<<28)|code,{}};
                group.values.reserve(hi-keep-lo);
                for(u32 at=lo;at<hi-keep;at++) {
                    const u32 pos=u32(order[at]&POS);
                    const int j=int(pos%T);
                    const u16* row=tokens.data()+size_t(pos/T)*(T+1);
                    if(j<4 || row[j-3]<=1 || row[j-4]<=1 || row[j+1]<=1) continue;
                    group.values.push_back(pack_short(row,j));
                }
                std::sort(group.values.begin(),group.values.end());
                if(!group.values.empty()) groups[a].push_back(std::move(group));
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
    fs::create_directories(dst);
    std::ofstream output(dst/"records.i64",std::ios::binary);
    std::vector<u64> keys;
    std::vector<u32> ends;
    u32 size=0,largest=0;
    for(const auto& section:groups) for(const auto& b:section) {
        keys.push_back(b.key);
        const auto n=u32(b.values.size());
        size+=n;
        largest=std::max(largest,n);
        ends.push_back(size);
        write(output,b.values);
    }
    output.close();
    if(!output || size>dropped || !std::is_sorted(keys.begin(),keys.end()))
        throw std::runtime_error("Bad backoff index");
    std::ofstream index(dst/"keys.i64",std::ios::binary),stops(dst/"ends.i32",std::ios::binary);
    write(index,keys);
    write(stops,ends);
    index.close(); stops.close();
    if(!index || !stops) throw std::runtime_error("Index write failed");
    std::ofstream report(dst/"backoff.json");
    report<<"{\"version\":1,\"rows\":"<<rows<<",\"groups\":"<<unique
          <<",\"primary\":"<<primary<<",\"dropped\":"<<dropped<<",\"keys\":"<<keys.size()
          <<",\"max\":"<<largest<<",\"records\":"<<size<<"}\n";
    report.close();
    if(!report) throw std::runtime_error("Report write failed");
    std::cout<<rows<<" rows, "<<keys.size()<<" keys, "<<size<<" earlier observations, max "
             <<largest<<", in "
             <<std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count()
             <<" s\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
