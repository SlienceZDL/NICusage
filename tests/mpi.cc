// CPU-only integration test for control timing. No NCCL calls or counter reads.
#include "phase.h"
#include <mpi.h>
#include <cstdlib>
#include <unistd.h>
int main(int argc,char** argv) {
  MPI_Init(&argc,&argv);
  int r,n;
  MPI_Comm_rank(MPI_COMM_WORLD,&r);
  MPI_Comm_size(MPI_COMM_WORLD,&n);
  if(n!=16 && n!=32) MPI_Abort(MPI_COMM_WORLD,2);
  unsetenv("NIC_SAMPLE");
  unsetenv("MSCCL_XML_FILES");
  timeline::begin(r,n);
  auto t0=timeline::now();
  usleep(15000);
  auto t1=timeline::now();
  timeline::end(r,n);
  long long dt=t1-t0;
  MPI_Allreduce(MPI_IN_PLACE,&dt,1,MPI_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
  timeline::emit(r,n,r%8,t0,t1,1,1,1,0,2147483648.*n/dt);
  MPI_Finalize();
  return 0;
}
