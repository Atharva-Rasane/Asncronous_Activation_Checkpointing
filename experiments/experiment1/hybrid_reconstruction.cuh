#pragma once
#include <cutlass/cutlass.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/layout/matrix.h>

using HybridHalf = cutlass::half_t;
using HybridTensorGemm = cutlass::gemm::device::Gemm<
    HybridHalf,cutlass::layout::RowMajor,
    HybridHalf,cutlass::layout::ColumnMajor,
    HybridHalf,cutlass::layout::ColumnMajor,
    float,cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<64,64,32>,cutlass::gemm::GemmShape<32,32,32>,
    cutlass::gemm::GemmShape<16,8,16>>;
using HybridSimtGemm = cutlass::gemm::device::Gemm<
    HybridHalf,cutlass::layout::RowMajor,
    HybridHalf,cutlass::layout::ColumnMajor,
    HybridHalf,cutlass::layout::ColumnMajor,
    float,cutlass::arch::OpClassSimt,cutlass::arch::Sm80>;
using SmallTileSimtGemm = cutlass::gemm::device::Gemm<
    HybridHalf,cutlass::layout::RowMajor,
    HybridHalf,cutlass::layout::ColumnMajor,
    HybridHalf,cutlass::layout::ColumnMajor,
    float,cutlass::arch::OpClassSimt,cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<32,32,8>,cutlass::gemm::GemmShape<32,32,8>,
    cutlass::gemm::GemmShape<1,1,1>>;
using LargeTileSimtGemm = cutlass::gemm::device::Gemm<
    HybridHalf,cutlass::layout::RowMajor,
    HybridHalf,cutlass::layout::ColumnMajor,
    HybridHalf,cutlass::layout::ColumnMajor,
    float,cutlass::arch::OpClassSimt,cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128,256,8>,cutlass::gemm::GemmShape<32,64,8>,
    cutlass::gemm::GemmShape<1,1,1>>;

template<class Gemm>
void launch_reconstruction_half(const half* weights,const half* input,half* output,
                                int width,int rows,int first_row,cudaStream_t stream) {
    using Element=typename Gemm::ElementA;
    auto a=reinterpret_cast<const Element*>(weights);
    auto b=reinterpret_cast<const Element*>(input+(size_t)first_row*width);
    auto d=reinterpret_cast<Element*>(output+(size_t)first_row*width);
    typename Gemm::Arguments args({width,rows,width},{a,width},{b,width},{d,width},{d,width},{1.0f,0.0f});
    auto status=Gemm::can_implement(args);
    if(status==cutlass::Status::kSuccess) {
        Gemm op;
        status=op(args,nullptr,stream);
    }
    if(status!=cutlass::Status::kSuccess) {
        fprintf(stderr,"CUTLASS %s reconstruction GEMM failed: %s; CUDA: %s; shared bytes %zu\n",
                cutlass::platform::is_same<Gemm,HybridSimtGemm>::value?"SIMT":"Tensor",
                cutlassGetStatusString(status),cudaGetErrorString(cudaGetLastError()),
                sizeof(typename Gemm::GemmKernel::SharedStorage));
        std::exit(1);
    }
}
