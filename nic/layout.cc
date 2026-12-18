// Compile this translation unit separately from nccl-tests (two different timer.h files).
#include <cuda_runtime.h>
#include "comm.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits.h>
#include <sys/stat.h>

extern "C" unsigned nic_index(void* ptr, int rank, int size) {
  auto* c = static_cast<ncclComm*>(ptr);
  int v = 0;
  Dl_info info{};
  struct stat a{}, b{};
  const char *expected = getenv("NIC_LIBRARY");
  if (!expected || ncclGetVersion(&v)!=ncclSuccess || v!=21212 ||
      !dladdr(dlsym(RTLD_DEFAULT, "ncclGetVersion"), &info) ||
      stat(expected,&a) || stat(info.dli_fname,&b) || a.st_dev!=b.st_dev || a.st_ino!=b.st_ino ||
      c->rank!=rank || c->nRanks!=size || c->cudaDev!=rank%8 || c->localRanks!=8 ||
      c->nNodes!=size/8 || c->localRank!=rank%8 ||
      !getenv("NCCL_BUFFSIZE") || c->buffSizes[NCCL_PROTO_SIMPLE]!=atoi(getenv("NCCL_BUFFSIZE")) ||
      c->mscclHostComm.numberOfMSCCLAlgorithms!=(getenv("MSCCL_XML_FILES") ? 1 : 0) ||
      c->mscclHostComm.nMscclRegistrations!=0) {
    fprintf(stderr, "NIC: rank %d library, communicator ABI, rank mapping, Simple buffer or XML count mismatch\n",rank);
    std::abort();
  }
  if (getenv("MSCCL_XML_FILES")) {
    auto const& algo = c->mscclHostComm.mscclDevComm.mscclAlgos[0];
    if (!getenv("NIC_XML_CHANNELS") || !getenv("NIC_XML_CHUNKS") ||
        !algo.isValid || !algo.inPlace || algo.ngpus!=size || algo.protocol!=NCCL_PROTO_SIMPLE ||
        algo.nChannels!=atoi(getenv("NIC_XML_CHANNELS")) || algo.nChannels>c->nChannels ||
        algo.nchunksPerLoop!=atoi(getenv("NIC_XML_CHUNKS"))) {
      fprintf(stderr, "NIC: rank %d loaded MSCCL plan or channel count mismatch\n",rank);
      std::abort();
    }
  }
  return c->mscclHostComm.workIndex;
}

// The upstream INFO line prints at most 20 ranks. Read the actual successors.
#include <mpi.h>
extern "C" void nic_routes(void* ptr,int rank,int size) {
  if(getenv("MSCCL_XML_FILES")) return;
  auto* c=static_cast<ncclComm*>(ptr);
  int local[33]={}, all[32][33]={};
  local[0]=c->nChannels;
  if(local[0]<1 || local[0]>32) std::abort();
  for(int j=0;j<local[0];j++) local[j+1]=c->channels[j].ring.next;
  MPI_Gather(local,33,MPI_INT,all,33,MPI_INT,0,MPI_COMM_WORLD);
  if(!rank) for(int j=0;j<local[0];j++) {
    printf("@@R %d",j);
    for(int r=0;r<size;r++) {
      if(all[r][0]!=local[0]) std::abort();
      printf(" %d",all[r][j+1]);
    }
    printf("\n");
  }
}
