// CPU-only harness. Link against v0.7.4 graph/{topo,xml}.cc with --gc-sections.
#include "core.h"
#include "comm.h"
#include <cstdarg>
#include <cstdio>
#include <memory>
ncclResult_t mscclGetAlgoFromXMLAndSetAlgo(const char*,mscclAlgorithm*,int,int,int);
void ncclDebugLog(ncclDebugLogLevel level,unsigned long,const char*,int,const char* fmt,...) {
  if(level!=NCCL_LOG_WARN) return;
  va_list a;
  va_start(a,fmt);
  vfprintf(stderr,fmt,a);
  va_end(a);
  fprintf(stderr,"\n");
}
int main(int argc,char** argv) {
  if(argc<3) return 2;
  const int n=atoi(argv[1]);
  auto a=std::unique_ptr<mscclAlgorithm>(new mscclAlgorithm);
  for(int i=2;i<argc;i++) {
    for(int r=0;r<n;r++) {
      if(mscclGetAlgoFromXMLAndSetAlgo(argv[i],a.get(),32,r,n)!=ncclSuccess ||
         !a->isValid || a->ngpus!=n || !a->inPlace || a->minBytes>2147483648LL ||
         a->maxBytes<=2147483648LL || 536870912%a->nchunksPerLoop) {
        fprintf(stderr,"FAILED %d %s\n",r,argv[i]);
        return 1;
      }
    }
    printf("OK %d %s\n",n,argv[i]);
  }
}
thread_local int ncclDebugNoWarn = 0;
