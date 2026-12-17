#pragma once
#include <cstdint>
extern "C" unsigned nic_index(void*,int,int);
namespace timeline {
using tick = long long;
tick now();
void begin(int rank, int size);
void end(int rank, int size);
void emit(int rank,int size,int gpu,tick start,tick stop,unsigned before,unsigned warm,unsigned after,
          long long wrong,double bw);
}
extern "C" void nic_routes(void*,int,int);
