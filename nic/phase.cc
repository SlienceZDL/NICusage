#include "phase.h"
#include <mpi.h>
#include <ctime>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <vector>
#include <thread>
#include <fcntl.h>
#include <unistd.h>

namespace timeline {
tick now() {
  timespec t;
  if (clock_gettime(CLOCK_MONOTONIC,&t)) std::abort();
  return 1000000000LL*t.tv_sec+t.tv_nsec;
}
static void fail(const char *s) {
  fprintf(stderr,"NIC: %s\n",s);
  MPI_Abort(MPI_COMM_WORLD,21);
  std::abort();
}
struct Sample { tick mid, latency; unsigned long long words; };
static std::vector<Sample> buf[8];
static std::thread reader[8];
static std::atomic<bool> done{false}, bad{false};
static int fds[8];
static bool enabled;
static const int rounds=80;
static tick stamps[4][2][rounds][4];
static void poll(int id) {
  char b[64];
  auto& v=buf[id];
  while (!done.load()) {
    tick t=now();
    ssize_t k=pread(fds[id],b,sizeof(b)-1,0);
    tick z=now();
    if(k<=0 || v.size()>=200000) {bad.store(true);return;}
    b[k]=0;
    errno=0;
    char *last=nullptr;
    auto words=strtoull(b,&last,10);
    if(errno || b[0]<'0' || b[0]>'9' || (*last && strcmp(last,"\n")) ||
       (!v.empty() && words<v.back().words)) {bad.store(true);return;}
    v.push_back({t+(z-t)/2,z-t,words});
    // Never busy-poll a shared driver. Actual read midpoints define every interval.
    timespec next{(t+100000)/1000000000LL,(t+100000)%1000000000LL};
    if(z<t+100000) clock_nanosleep(CLOCK_MONOTONIC,TIMER_ABSTIME,&next,nullptr);
  }
}
static void sync_hosts(int rank,int size,int phase) {
  if(rank%8) return;
  for(int other=8;other<size;other+=8) {
    if(rank && rank!=other) continue;
    for(int i=0;i<rounds;i++) {
      auto *s=stamps[other/8][phase][i];
      if(!rank) {
        s[0]=now();
        MPI_Send(s,1,MPI_LONG_LONG,other,751,MPI_COMM_WORLD);
        MPI_Recv(s+1,2,MPI_LONG_LONG,other,752,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
        s[3]=now();
      } else {
        MPI_Recv(s,1,MPI_LONG_LONG,0,751,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
        s[1]=now();
        s[2]=now();
        MPI_Send(s+1,2,MPI_LONG_LONG,0,752,MPI_COMM_WORLD);
      }
    }
  }
}
void begin(int rank,int size) {
  if(size!=16 && size!=32) fail("need 16 or 32 ranks");
  enabled=getenv("NIC_SAMPLE") && !strcmp(getenv("NIC_SAMPLE"),"1");
  sync_hosts(rank,size,0);
  if(enabled && rank%8==0) {
    for(int id=0;id<8;id++) {
      char path[256];
      snprintf(path,sizeof(path),"/sys/class/infiniband/mlx5_bond_%d/ports/1/counters/port_%s_data",
               1+id%4,id<4?"xmit":"rcv");
      fds[id]=open(path,O_RDONLY|O_CLOEXEC);
      if(fds[id]<0) fail(path);
      buf[id].reserve(200000);
      reader[id]=std::thread(poll,id);
    }
  }
  MPI_Barrier(MPI_COMM_WORLD);
  usleep(22000);
  MPI_Barrier(MPI_COMM_WORLD);
}
void end(int rank,int size) {
  MPI_Barrier(MPI_COMM_WORLD);
  usleep(22000);
  if(enabled && rank%8==0) {
    done.store(true);
    for(int id=0;id<8;id++) {
      reader[id].join();
      close(fds[id]);
      if(bad.load() || buf[id].size()<2) fail("counter read, reset, or sample limit");
    }
  }
  sync_hosts(rank,size,1);
}
struct Row {int rank,gpu; tick a,b; unsigned w0,w1,w2; long long wrong; double bw;};
void emit(int rank,int size,int gpu,tick start,tick stop,unsigned before,unsigned warm,unsigned after,
          long long wrong,double bw) {
  const unsigned xml=getenv("MSCCL_XML_FILES")?1:0;
  if(gpu!=rank%8 || wrong || before!=1 || warm!=before+10*xml || after!=warm+xml)
    fail("incorrect data, rank placement or MSCCL workIndex");
  Row local{rank,gpu,start,stop,before,warm,after,wrong,bw}, rows[32];
  MPI_Gather(&local,sizeof(Row),MPI_BYTE,rows,sizeof(Row),MPI_BYTE,0,MPI_COMM_WORLD);
  if(rank==0) {
    printf("\n");
    for(int i=0;i<size;i++) {
      Row &r=rows[i];
      printf("@@T %d %d %lld %lld %u %u %u %lld %.15g\n",r.rank,r.gpu,r.a,r.b,r.w0,r.w1,r.w2,r.wrong,r.bw);
    }
    for(int h=1;h<size/8;h++) for(int j=0;j<2;j++) for(auto &t:stamps[h][j])
      printf("@@P %d %d %lld %lld %lld %lld\n",h,j,t[0],t[1],t[2],t[3]);
  }
  // Only after validation. No result files are fetched by scp.
  if(enabled) for(int leader=0;leader<size;leader+=8) for(int id=0;id<8;id++) {
    if(rank && rank==leader) {
      int n=buf[id].size();
      MPI_Send(&n,1,MPI_INT,0,760,MPI_COMM_WORLD);
      MPI_Send(buf[id].data(),n*sizeof(Sample),MPI_BYTE,0,761,MPI_COMM_WORLD);
    } else if(!rank) {
      auto &v=buf[id];
      if(leader) {
        int n=0;
        MPI_Recv(&n,1,MPI_INT,leader,760,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
        if(n<2 || n>200000) fail("sample count");
        v.resize(n);
        MPI_Recv(v.data(),n*sizeof(Sample),MPI_BYTE,leader,761,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
      }
      for(const auto &s:v)
        printf("@@D %d %d %lld %llu %lld\n",leader/8,id,s.mid,s.words,s.latency);
      printf("@@C %d %d %zu\n",leader/8,id,v.size());
    }
  }
  if(!rank) {printf("@@Z %d\n",size);fflush(stdout);}
  MPI_Barrier(MPI_COMM_WORLD);
}
}
