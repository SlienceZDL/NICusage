"""Generate the measurement build in an empty private directory. Keep vendor/ read-only."""

import shutil
import sys
from pathlib import Path

src = Path(__file__).resolve().parents[1] / "vendor"
dst = Path(sys.argv[1]).resolve()
shutil.copytree(src / "nccl-tests", dst)
api = (src / "msccl/nccl.h.in").read_text()
for key, value in dict(Major=2, Minor=12, Patch=12, Suffix="", Version=21212).items():
    api = api.replace("$" + "{nccl:" + key + "}", str(value))
assert "$" + "{nccl:" not in api
(dst / "src/nccl.h").write_text(api)
p = dst / "src/common.cu"
s = p.read_text().replace('#include "common.h"', '#include "common.h"\n#include "phase.h"', 1)
a = s.index("testResult_t BenchTime(")
b = s.index("void setupArgs(", a)
c = s.index("  // Warm-up for large size", b)
d = s.index("  // Benchmark", c)
e = s.index("      TESTCHECK(BenchTime(args, type, op, root, 0));", d)
f = s.index('      PRINT("\\n");', e)
s = (
    s[:a]
    + r"""static unsigned index0, index1;
testResult_t BenchTime(struct threadArgs *args,ncclDataType_t type,ncclRedOp_t op,int root,int in_place) {
  if (iters!=1 || args->nThreads!=1 || agg_iters!=1 || !in_place || datacheck!=1 ||
      args->nGpus!=1 || cudaGraphLaunches || blocking_coll || average!=1 || run_cycles!=1 ||
      args->minbytes!=args->maxbytes || args->expectedBytes!=2147483648ull ||
      type!=ncclFloat || op!=ncclSum || !args->reportErrors) return testInternalError;
  const int rank=args->proc, nr=args->nProcs;
  TESTCHECK(args->collTest->initData(args,type,op,root,99,1));
  Barrier(args);
  timeline::begin(rank,nr);
  const auto t0=timeline::now();
  TESTCHECK(startColl(args,type,op,root,1,0));
  TESTCHECK(completeColl(args));
  const auto t1=timeline::now();
  timeline::end(rank,nr);
  unsigned index2=nic_index(args->comms[0],rank,nr);
  double sec=(t1-t0)*1.e-9,algBw=0,busBw=0;
  Allreduce(args,&sec,average);
  args->collTest->getBw(args->nbytes/wordSize(type),wordSize(type),sec,&algBw,&busBw,nr);
  int64_t wrong=0;
  TESTCHECK(CheckData(args,type,op,root,1,&wrong));
  long long globalWrong=wrong;
  Allreduce(args,&globalWrong,4);
  PRINT("      N/A     N/A     N/A    N/A  %7.1f  %6.2f  %6.2f  %5lld",sec*1e6,algBw,busBw,globalWrong);
  timeline::emit(rank,nr,args->gpus[0],t0,t1,index0,index1,index2,globalWrong,algBw);
  nic_routes(args->comms[0],rank,nr);
  args->bw[0]+=busBw;
  args->bw_count[0]++;
  return testSuccess;
}

"""
    + s[b:c]
    + r"""  if(warmup_iters!=10) return testInternalError;
  setupArgs(args->maxbytes,type,args);
  index0=nic_index(args->comms[0],args->proc,args->nProcs);
  TESTCHECK(args->collTest->initData(args,type,op,root,25,1));
  for(int j=0;j<warmup_iters;j++) {
    TESTCHECK(startColl(args,type,op,root,1,j));
  }
  TESTCHECK(completeColl(args));
  index1=nic_index(args->comms[0],args->proc,args->nProcs);
"""
    + s[d:e]
    + "      TESTCHECK(BenchTime(args, type, op, root, 1));\n"
    + s[f:]
)
assert s.count("TESTCHECK(BenchTime(") == 1
p.write_text(s)
