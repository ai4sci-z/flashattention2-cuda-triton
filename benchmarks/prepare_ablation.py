"""Generate one controlled CUDA ablation from this checkout's current source.

No compilation or GPU work is performed. Existing output directories are never
overwritten. Generated sources and their parent hashes are recorded together.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil


SCALAR_MMA = '''// Controlled Tensor Core ablation. Preserve the m16n8k16 fragment contract
// and its FP16 operands/FP32 accumulators using scalar FMA and warp shuffles.
__device__ __forceinline__ void mma(Accumulator& c, const AFragment& a, const BFragment& b) {
    const int lane=threadIdx.x&31;
    #pragma unroll
    for(int k=0;k<16;++k) {
        const int pair=(k%8)/2;
        const int source_a=(lane/4)*4+pair;
        const int source_b=(lane%4)*8+pair;
        const unsigned a0=__shfl_sync(0xffffffffu,a.x[(k/8)*2],source_a);
        const unsigned a1=__shfl_sync(0xffffffffu,a.x[(k/8)*2+1],source_a);
        const unsigned b0=__shfl_sync(0xffffffffu,b.x[k/8],source_b);
        const unsigned b1=__shfl_sync(0xffffffffu,b.x[k/8],source_b+4);
        const int shift=(k%2)*16;
        const float av0=__half2float(__ushort_as_half((a0>>shift)&65535u));
        const float av1=__half2float(__ushort_as_half((a1>>shift)&65535u));
        const float bv0=__half2float(__ushort_as_half((b0>>shift)&65535u));
        const float bv1=__half2float(__ushort_as_half((b1>>shift)&65535u));
        c.x[0]=fmaf(av0,bv0,c.x[0]);
        c.x[1]=fmaf(av0,bv1,c.x[1]);
        c.x[2]=fmaf(av1,bv0,c.x[2]);
        c.x[3]=fmaf(av1,bv1,c.x[3]);
    }
}
'''


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError('Current source does not match the expected controlled ablation site')
    return text.replace(old, new, 1)


def transform(header, variant):
    if variant == 'no-pipeline':
        header = replace_once(header,
            ' auto first=forward<D,W,N,true,true,false,true,true,true,true,false,false,4,3,4,false,true,false,0,0,7,0,1>;',
            ' auto first=forward<D,W,N,false,true,false,true,true,true,true,false,false,4,3,4,false,true,false,0,0,7,0,1>;')
        return replace_once(header, ' first<<<grid,128,bytes,stream>>>',
                            ' first<<<grid,128,2*N*D*sizeof(Half),stream>>>')
    if variant == 'no-swizzle':
        return replace_once(header,
            '    return row*D + (col ^ ((row % (D < 64 ? D/8 : 8))*8));',
            '    return row*D + col;')
    begin = header.index('__device__ __forceinline__ void mma(')
    end = header.index('\n__device__ __forceinline__ unsigned packed', begin)
    return header[:begin] + SCALAR_MMA + header[end:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', required=True, choices=['no-pipeline', 'no-swizzle', 'scalar'])
    parser.add_argument('--output', type=Path, help='New directory under this project/build')
    parser.add_argument('--validate-only', action='store_true', help='Check the transformation without writing files')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output or Path('build') / ('ablation-' + args.variant)
    output = (root / output).resolve() if not output.is_absolute() else output.resolve()
    build = (root / 'build').resolve()
    if output == build or build not in output.parents:
        parser.error('--output must be a new subdirectory of this project/build')
    if output.exists():
        parser.error('Output already exists; choose a new directory')
    suffix = hashlib.sha256(str(output.relative_to(root)).encode()).hexdigest()[:10]
    module = 'project2_ablate_' + args.variant.replace('-', '_') + '_' + suffix
    sources = [f for folder in ('src', 'csrc') for f in (root / folder).rglob('*')
               if f.is_file() and f.suffix in {'.py', '.cu', '.cuh', '.cpp', '.h', '.hpp'}
               and '__pycache__' not in f.parts]
    header_path = Path('csrc/register_forward.cuh')
    header = transform((root / header_path).read_text(), args.variant)
    loader_path = Path('src/fa2/cuda.py')
    loader = (root / loader_path).read_text()
    loader, changed = re.subn(r'load\(name="[A-Za-z0-9_]+"', 'load(name="' + module + '"', loader)
    if changed != 1:
        raise ValueError('Expected one CUDA extension loader name')
    manifest = {'variant': args.variant, 'parent_root': str(root), 'output_root': str(output),
                'extension_name': module, 'GPU_used': False, 'compilation_performed': False,
                'controlled_change': {'no-pipeline': 'Pass1 uses one K/V buffer; dynamic shared memory 16KiB at D128',
                    'no-swizzle': 'Shared-memory producer/consumer address helper uses row-major layout',
                    'scalar': 'Only m16n8k16 MMA helper replaced by scalar FP32 FMA and warp shuffles'}[args.variant],
                'parent_sha256': {str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest() for f in sources}}
    if args.validate_only:
        print(json.dumps({**manifest, 'validated': True, 'files_written': 0}, indent=2))
        return
    output.mkdir(parents=True, exist_ok=False)
    for source in sources:
        target = output / source.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    (output / header_path).write_text(header)
    (output / loader_path).write_text(loader)
    manifest['generated_sha256'] = {str(f.relative_to(output)): hashlib.sha256(f.read_bytes()).hexdigest()
                                    for f in output.rglob('*') if f.is_file()}
    (output / 'ablation-manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps({'variant': args.variant, 'output': str(output), 'extension_name': module,
                      'manifest': str(output / 'ablation-manifest.json'), 'GPU_used': False}))


if __name__ == '__main__':
    main()
