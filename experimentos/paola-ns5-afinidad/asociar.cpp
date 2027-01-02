// Co-occurrence counts on the ordered training prefix. No fitting and no external data.
// c++ -std=c++17 -O3 -pthread asociar.cpp -o asociar
// Input is the exported token matrix (little-endian uint16) and two u8 columns.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using U16 = std::uint16_t;
using U32 = std::uint32_t;
using U8 = std::uint8_t;
constexpr int V = 16384, STRIDE = 1001, GROUPS = 8, BINS = 3, BLOCK = 200;

template<class T>
std::vector<T> load(const std::string& path, size_t count) {
    std::ifstream f(path, std::ios::binary);
    std::vector<T> data(count);
    if (!f.read(reinterpret_cast<char*>(data.data()), count*sizeof(T)))
        throw std::runtime_error("Incomplete training prefix");
    return data;
}

template<class T>
void send(std::ofstream& out, const std::vector<T>& data) {
    if (!out.write(reinterpret_cast<const char*>(data.data()), data.size()*sizeof(T)))
        throw std::runtime_error("Write error");
}

int main(int argc, char** argv) try {
    if (argc != 7)
        throw std::runtime_error("Usage: asociar TOKENS LANG WIKI ROWS OUTPUT THREADS");
    const int rows = std::stoi(argv[4]);
    const int threads = std::stoi(argv[6]);
    U16 test=1;
    if (*reinterpret_cast<U8*>(&test)!=1 || rows<1 || rows>500000 || threads<1 || threads>64)
        throw std::runtime_error("Bad byte order, prefix size or number of workers");
    const auto words = load<U16>(argv[1],size_t(rows)*STRIDE);
    const auto lang = load<U8>(argv[2],rows);
    const auto wiki = load<U8>(argv[3],rows);
    std::vector<U32> totals(GROUPS*BINS), freq(size_t(GROUPS)*BINS*V);
    std::vector<U32> table(size_t(V)*V);
    std::vector<U16> tokens;
    tokens.reserve(size_t(rows)*500);
    std::vector<U32> ends(1,0);
    // Each observed target belongs to exactly one window in its own document.
    // The overlap token at the beginning of each row is excluded.
    for (int i=0;i<rows;++i) {
        if (lang[i]>3 || wiki[i]>1)
            throw std::runtime_error("Invalid training metadata");
        const int group = lang[i]*2+wiki[i];
        const U16* begin = words.data()+size_t(i)*STRIDE;
        int n=0;
        std::array<U16,BLOCK> buf{};
        auto flush=[&]() {
            if (n>=16) {
                int cell=group*BINS+(n>64)+(n>128);
                ++totals[cell];
                std::sort(buf.begin(),buf.begin()+n);
                auto end = std::unique(buf.begin(),buf.begin()+n);
                for (auto k=buf.begin();k!=end;++k) {
                    tokens.push_back(*k);
                    ++freq[cell*V+*k];
                }
                ends.push_back(static_cast<U32>(tokens.size()));
            }
            n=0;
        };
        for (int j=1;j<STRIDE;++j) {
            U16 w=begin[j];
            if (w>=V) throw std::runtime_error("Bad token id");
            if (w<2) flush();
            else { buf[n++]=w; if (n==BLOCK) flush(); }
        }
        flush();
    }
    std::cout << rows << " rows, " << ends.size()-1 << " windows, " << tokens.size()
              << " distinct token incidences" << std::endl;
    // Sort references by the leading id. A worker owns every row it writes.
    // Counts are triangular. Only the smaller id indexes the first dimension.
    std::vector<U32> offsets(V+1);
    for (auto w:tokens) ++offsets[w+1];
    for (int w=1;w<=V;++w) offsets[w]+=offsets[w-1];
    std::vector<U32> next=offsets;
    std::vector<U32> pos(tokens.size());
    std::vector<U8> remaining(tokens.size());
    for (size_t j=1;j<ends.size();++j) {
        const U32 end=ends[j];
        for (U32 k=ends[j-1];k<end;++k) {
            U32 r=next[tokens[k]]++;
            pos[r]=k+1;
            remaining[r]=static_cast<U8>(end-k-1);
        }
    }
    auto count = [&](int worker) {
        for (int w=worker;w<V;w+=threads) {
            U32* local=table.data()+size_t(w)*V;
            for (U32 j=offsets[w];j<offsets[w+1];++j) {
                const U16* p=tokens.data()+pos[j];
                for (int b=0;b<remaining[j];++b) ++local[p[b]];
            }
        }
    };
    std::vector<std::thread> tasks;
    for (int t=1;t<threads;++t) tasks.emplace_back(count,t);
    count(0);
    for (auto& t:tasks) t.join();
    std::ofstream out(argv[5],std::ios::binary);
    send(out,totals); send(out,freq); send(out,table);
    out.close();
    if (!out) throw std::runtime_error("Incomplete file");
    std::cout << "Done" << std::endl;
    return 0;
} catch(const std::exception& e) {
    std::cerr << e.what() << '\n'; return 1;
}
