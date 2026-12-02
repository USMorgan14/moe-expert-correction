// A tiny SPIR-V assembler and the one compute shader the polling test needs, so no shader compiler is required.
// The shader is the equivalent of this GLSL (binding 0 = the flag the CPU writes, binding 1 = the flag the GPU writes):
//
//   layout(local_size_x = 1) in;
//   layout(binding = 0) buffer In  { uint d[]; } cpu;   // d[0] flag, d[1] iterations, d[2] max polls per wait
//   layout(binding = 1) buffer Out { uint d[]; } gpu;   // d[0] flag, d[1] status (1 = done, 0xDEAD0000 | i = gave up at i)
//   void main() {
//     uint n = cpu.d[1], maxPolls = cpu.d[2];
//     for (uint i = 1; i <= n; i++) {
//       uint polls = 0;
//       while (atomicLoad(cpu.d[0], device, acquire) != i)
//         if (++polls > maxPolls) { atomicStore(gpu.d[1], 0xDEAD0000u | i, device, release); return; }
//       atomicStore(gpu.d[0], i, device, release);
//     }
//     atomicStore(gpu.d[1], 1u, device, release);
//   }
using System.Collections.Generic;
using System.Text;

namespace KillTests;

sealed class SpvBuilder
{
    readonly List<uint> _w = new();
    uint _next = 1;

    public uint Id() => _next++;

    public void Op(int opcode, params uint[] operands)
    {
        _w.Add(((uint)(operands.Length + 1) << 16) | (uint)opcode);
        _w.AddRange(operands);
    }

    /// <summary>A literal string: UTF-8, nul-terminated, padded to whole words.</summary>
    public static uint[] Str(string s)
    {
        byte[] b = Encoding.UTF8.GetBytes(s);
        var words = new uint[b.Length / 4 + 1];
        for (int i = 0; i < b.Length; i++) words[i / 4] |= (uint)b[i] << (8 * (i % 4));
        return words;
    }

    public uint[] Build(uint version)
    {
        var all = new List<uint> { 0x07230203u, version, 0u, _next, 0u };
        all.AddRange(_w);
        return all.ToArray();
    }
}

static class SpirV
{
    // Opcodes
    const int OpMemoryModel = 14, OpEntryPoint = 15, OpExecutionMode = 16, OpCapability = 17, OpTypeVoid = 19, OpTypeBool = 20,
        OpTypeInt = 21, OpTypeRuntimeArray = 29, OpTypeStruct = 30, OpTypePointer = 32, OpTypeFunction = 33, OpConstant = 43,
        OpFunction = 54, OpFunctionEnd = 56, OpVariable = 59, OpLoad = 61, OpStore = 62, OpAccessChain = 65, OpDecorate = 71,
        OpMemberDecorate = 72, OpIAdd = 128, OpIEqual = 170, OpUGreaterThan = 172, OpULessThanEqual = 178, OpBitwiseOr = 197,
        OpAtomicLoad = 227, OpAtomicStore = 228, OpLoopMerge = 246, OpSelectionMerge = 247, OpLabel = 248, OpBranch = 249,
        OpBranchConditional = 250, OpReturn = 253;
    // Enumerants
    const uint CapShader = 1, AddrLogical = 0, MemGlsl450 = 1, ModelGLCompute = 5, ModeLocalSize = 17,
        DecBlock = 2, DecArrayStride = 6, DecCoherent = 23, DecBinding = 33, DecDescriptorSet = 34, DecOffset = 35,
        StorageFunction = 7, StorageBuffer = 12, ScopeDevice = 1,
        SemAcquireUniform = 0x2 | 0x40, SemReleaseUniform = 0x4 | 0x40;

    /// <summary>
    /// The polling shader. With <paramref name="payload"/>, after each flag it copies three words of an 8 KB payload
    /// (cpu.d[3], cpu.d[1026], cpu.d[2050]) into gpu.d[2..4] before answering, so the CPU can check the GPU read
    /// fresh data, not stale cache lines. <paramref name="coherent"/> decorates both buffers Coherent.
    /// </summary>
    public static uint[] PollShader(bool payload = false, bool coherent = false)
    {
        var b = new SpvBuilder();
        uint tVoid = b.Id(), tFn = b.Id(), tUint = b.Id(), tBool = b.Id(), tArr = b.Id(), tStruct = b.Id();
        uint tPtrStruct = b.Id(), tPtrUint = b.Id(), tPtrFnUint = b.Id();
        uint c0 = b.Id(), c1 = b.Id(), c2 = b.Id(), cAcq = b.Id(), cRel = b.Id(), cDead = b.Id();
        uint vIn = b.Id(), vOut = b.Id(), main = b.Id();
        uint lEntry = b.Id(), lOh = b.Id(), lOcond = b.Id(), lObody = b.Id(), lIh = b.Id(), lIcond = b.Id(), lIbody = b.Id();
        uint lFail = b.Id(), lSm = b.Id(), lIc = b.Id(), lIm = b.Id(), lOc = b.Id(), lOm = b.Id();
        uint vI = b.Id(), vPolls = b.Id();
        uint pN = b.Id(), n = b.Id(), pMax = b.Id(), maxp = b.Id(), pIn = b.Id(), pOut = b.Id(), pSt = b.Id();
        uint iv = b.Id(), cond = b.Id(), flag = b.Id(), iv2 = b.Id(), match = b.Id(), pv = b.Id(), pv1 = b.Id(), over = b.Id();
        uint iv3 = b.Id(), code = b.Id(), iv4 = b.Id(), iv5 = b.Id(), iv6 = b.Id();
        uint c3 = b.Id(), c4 = b.Id(), c1026 = b.Id(), c2050 = b.Id();
        uint pa = b.Id(), va = b.Id(), pb = b.Id(), vb = b.Id(), pc = b.Id(), vc = b.Id(), qa = b.Id(), qb = b.Id(), qc = b.Id();

        b.Op(OpCapability, CapShader);
        b.Op(OpMemoryModel, AddrLogical, MemGlsl450);
        var ep = new List<uint> { ModelGLCompute, main };
        ep.AddRange(SpvBuilder.Str("main"));
        b.Op(OpEntryPoint, ep.ToArray());
        b.Op(OpExecutionMode, main, ModeLocalSize, 1, 1, 1);

        b.Op(OpDecorate, tArr, DecArrayStride, 4);
        b.Op(OpMemberDecorate, tStruct, 0, DecOffset, 0);
        b.Op(OpDecorate, tStruct, DecBlock);
        b.Op(OpDecorate, vIn, DecDescriptorSet, 0);
        b.Op(OpDecorate, vIn, DecBinding, 0);
        b.Op(OpDecorate, vOut, DecDescriptorSet, 0);
        b.Op(OpDecorate, vOut, DecBinding, 1);
        if (coherent)
        {
            b.Op(OpDecorate, vIn, DecCoherent);
            b.Op(OpDecorate, vOut, DecCoherent);
        }

        b.Op(OpTypeVoid, tVoid);
        b.Op(OpTypeFunction, tFn, tVoid);
        b.Op(OpTypeInt, tUint, 32, 0);
        b.Op(OpTypeBool, tBool);
        b.Op(OpTypeRuntimeArray, tArr, tUint);
        b.Op(OpTypeStruct, tStruct, tArr);
        b.Op(OpTypePointer, tPtrStruct, StorageBuffer, tStruct);
        b.Op(OpTypePointer, tPtrUint, StorageBuffer, tUint);
        b.Op(OpTypePointer, tPtrFnUint, StorageFunction, tUint);
        b.Op(OpConstant, tUint, c0, 0);
        b.Op(OpConstant, tUint, c1, 1);  // also the Device scope
        b.Op(OpConstant, tUint, c2, 2);
        b.Op(OpConstant, tUint, cAcq, SemAcquireUniform);
        b.Op(OpConstant, tUint, cRel, SemReleaseUniform);
        b.Op(OpConstant, tUint, cDead, 0xDEAD0000u);
        if (payload)
        {
            b.Op(OpConstant, tUint, c3, 3);
            b.Op(OpConstant, tUint, c4, 4);
            b.Op(OpConstant, tUint, c1026, 3 + 1023);
            b.Op(OpConstant, tUint, c2050, 3 + 2047);
        }
        b.Op(OpVariable, tPtrStruct, vIn, StorageBuffer);
        b.Op(OpVariable, tPtrStruct, vOut, StorageBuffer);

        b.Op(OpFunction, tVoid, main, 0, tFn);
        b.Op(OpLabel, lEntry);
        b.Op(OpVariable, tPtrFnUint, vI, StorageFunction);
        b.Op(OpVariable, tPtrFnUint, vPolls, StorageFunction);
        b.Op(OpAccessChain, tPtrUint, pN, vIn, c0, c1);
        b.Op(OpLoad, tUint, n, pN);
        b.Op(OpAccessChain, tPtrUint, pMax, vIn, c0, c2);
        b.Op(OpLoad, tUint, maxp, pMax);
        b.Op(OpAccessChain, tPtrUint, pIn, vIn, c0, c0);
        b.Op(OpAccessChain, tPtrUint, pOut, vOut, c0, c0);
        b.Op(OpAccessChain, tPtrUint, pSt, vOut, c0, c1);
        b.Op(OpStore, vI, c1);
        b.Op(OpBranch, lOh);

        b.Op(OpLabel, lOh);                       // outer loop header
        b.Op(OpLoopMerge, lOm, lOc, 0);
        b.Op(OpBranch, lOcond);
        b.Op(OpLabel, lOcond);
        b.Op(OpLoad, tUint, iv, vI);
        b.Op(OpULessThanEqual, tBool, cond, iv, n);
        b.Op(OpBranchConditional, cond, lObody, lOm);
        b.Op(OpLabel, lObody);
        b.Op(OpStore, vPolls, c0);
        b.Op(OpBranch, lIh);

        b.Op(OpLabel, lIh);                       // inner loop: spin on the CPU's flag
        b.Op(OpLoopMerge, lIm, lIc, 0);
        b.Op(OpBranch, lIcond);
        b.Op(OpLabel, lIcond);
        b.Op(OpAtomicLoad, tUint, flag, pIn, c1, cAcq);
        b.Op(OpLoad, tUint, iv2, vI);
        b.Op(OpIEqual, tBool, match, flag, iv2);
        b.Op(OpBranchConditional, match, lIm, lIbody);
        b.Op(OpLabel, lIbody);
        b.Op(OpLoad, tUint, pv, vPolls);
        b.Op(OpIAdd, tUint, pv1, pv, c1);
        b.Op(OpStore, vPolls, pv1);
        b.Op(OpUGreaterThan, tBool, over, pv1, maxp);
        b.Op(OpSelectionMerge, lSm, 0);
        b.Op(OpBranchConditional, over, lFail, lSm);
        b.Op(OpLabel, lFail);                     // gave up: report where, and stop
        b.Op(OpLoad, tUint, iv3, vI);
        b.Op(OpBitwiseOr, tUint, code, cDead, iv3);
        b.Op(OpAtomicStore, pSt, c1, cRel, code);
        b.Op(OpReturn);
        b.Op(OpLabel, lSm);
        b.Op(OpBranch, lIc);
        b.Op(OpLabel, lIc);
        b.Op(OpBranch, lIh);

        b.Op(OpLabel, lIm);                       // seen: answer with the same number
        if (payload)
        {
            b.Op(OpAccessChain, tPtrUint, pa, vIn, c0, c3);
            b.Op(OpLoad, tUint, va, pa);
            b.Op(OpAccessChain, tPtrUint, pb, vIn, c0, c1026);
            b.Op(OpLoad, tUint, vb, pb);
            b.Op(OpAccessChain, tPtrUint, pc, vIn, c0, c2050);
            b.Op(OpLoad, tUint, vc, pc);
            b.Op(OpAccessChain, tPtrUint, qa, vOut, c0, c2);
            b.Op(OpStore, qa, va);
            b.Op(OpAccessChain, tPtrUint, qb, vOut, c0, c3);
            b.Op(OpStore, qb, vb);
            b.Op(OpAccessChain, tPtrUint, qc, vOut, c0, c4);
            b.Op(OpStore, qc, vc);
        }
        b.Op(OpLoad, tUint, iv4, vI);
        b.Op(OpAtomicStore, pOut, c1, cRel, iv4);
        b.Op(OpBranch, lOc);
        b.Op(OpLabel, lOc);
        b.Op(OpLoad, tUint, iv5, vI);
        b.Op(OpIAdd, tUint, iv6, iv5, c1);
        b.Op(OpStore, vI, iv6);
        b.Op(OpBranch, lOh);

        b.Op(OpLabel, lOm);
        b.Op(OpAtomicStore, pSt, c1, cRel, c1);
        b.Op(OpReturn);
        b.Op(OpFunctionEnd);
        return b.Build(0x00010300u);  // SPIR-V 1.3: StorageBuffer is core
    }
}
