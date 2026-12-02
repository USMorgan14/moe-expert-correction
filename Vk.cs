// Minimal Vulkan interop for the kill tests: no SDK needed, only the
// vulkan-1.dll loader that ships with the GPU driver. Struct layouts follow
// vulkan_core.h for 64-bit Windows; non-dispatchable handles are uint64.
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text;

namespace KillTests;

static unsafe class Vk
{
    const string Lib = "vulkan-1";

    public const int SUCCESS = 0, NOT_READY = 1, TIMEOUT = 2;

    public const uint QUEUE_GRAPHICS = 0x1, QUEUE_COMPUTE = 0x2, QUEUE_TRANSFER = 0x4;
    public const uint MEM_DEVICE_LOCAL = 0x1, MEM_HOST_VISIBLE = 0x2, MEM_HOST_COHERENT = 0x4, MEM_HOST_CACHED = 0x8;
    public const uint BUF_TRANSFER_SRC = 0x1, BUF_TRANSFER_DST = 0x2, BUF_STORAGE = 0x20;
    public const uint STAGE_TOP = 0x1, STAGE_TRANSFER = 0x1000, STAGE_BOTTOM = 0x2000, STAGE_HOST = 0x4000, STAGE_ALL = 0x10000;
    public const uint ACCESS_TRANSFER_READ = 0x800, ACCESS_TRANSFER_WRITE = 0x1000, ACCESS_HOST_READ = 0x2000, ACCESS_HOST_WRITE = 0x4000;

    public const int ST_APPLICATION_INFO = 0, ST_INSTANCE_CREATE_INFO = 1, ST_DEVICE_QUEUE_CREATE_INFO = 2,
        ST_DEVICE_CREATE_INFO = 3, ST_SUBMIT_INFO = 4, ST_MEMORY_ALLOCATE_INFO = 5, ST_FENCE_CREATE_INFO = 8,
        ST_SEMAPHORE_CREATE_INFO = 9, ST_BUFFER_CREATE_INFO = 12, ST_COMMAND_POOL_CREATE_INFO = 39,
        ST_COMMAND_BUFFER_ALLOCATE_INFO = 40, ST_COMMAND_BUFFER_BEGIN_INFO = 42, ST_MEMORY_BARRIER = 46,
        ST_TIMELINE_FEATURES = 1000207000, ST_SEMAPHORE_TYPE_CREATE_INFO = 1000207002,
        ST_TIMELINE_SEMAPHORE_SUBMIT_INFO = 1000207003, ST_SEMAPHORE_WAIT_INFO = 1000207004,
        ST_SEMAPHORE_SIGNAL_INFO = 1000207005;

    public static readonly uint API_1_3 = (1u << 22) | (3u << 12);

    [StructLayout(LayoutKind.Sequential)] public struct ApplicationInfo { public int sType; public void* pNext; public byte* pApplicationName; public uint applicationVersion; public byte* pEngineName; public uint engineVersion; public uint apiVersion; }
    [StructLayout(LayoutKind.Sequential)] public struct InstanceCreateInfo { public int sType; public void* pNext; public uint flags; public ApplicationInfo* pApplicationInfo; public uint enabledLayerCount; public byte** ppEnabledLayerNames; public uint enabledExtensionCount; public byte** ppEnabledExtensionNames; }
    [StructLayout(LayoutKind.Sequential)] public struct DeviceQueueCreateInfo { public int sType; public void* pNext; public uint flags; public uint queueFamilyIndex; public uint queueCount; public float* pQueuePriorities; }
    [StructLayout(LayoutKind.Sequential)] public struct DeviceCreateInfo { public int sType; public void* pNext; public uint flags; public uint queueCreateInfoCount; public DeviceQueueCreateInfo* pQueueCreateInfos; public uint enabledLayerCount; public byte** ppEnabledLayerNames; public uint enabledExtensionCount; public byte** ppEnabledExtensionNames; public void* pEnabledFeatures; }
    [StructLayout(LayoutKind.Sequential)] public struct TimelineFeatures { public int sType; public void* pNext; public uint timelineSemaphore; }
    [StructLayout(LayoutKind.Sequential)] public struct QueueFamilyProperties { public uint queueFlags; public uint queueCount; public uint timestampValidBits; public uint gw, gh, gd; }
    [StructLayout(LayoutKind.Sequential)] public struct BufferCreateInfo { public int sType; public void* pNext; public uint flags; public ulong size; public uint usage; public int sharingMode; public uint queueFamilyIndexCount; public uint* pQueueFamilyIndices; }
    [StructLayout(LayoutKind.Sequential)] public struct MemoryRequirements { public ulong size; public ulong alignment; public uint memoryTypeBits; }
    [StructLayout(LayoutKind.Sequential)] public struct MemoryAllocateInfo { public int sType; public void* pNext; public ulong allocationSize; public uint memoryTypeIndex; }
    [StructLayout(LayoutKind.Sequential)] public struct CommandPoolCreateInfo { public int sType; public void* pNext; public uint flags; public uint queueFamilyIndex; }
    [StructLayout(LayoutKind.Sequential)] public struct CommandBufferAllocateInfo { public int sType; public void* pNext; public ulong commandPool; public int level; public uint commandBufferCount; }
    [StructLayout(LayoutKind.Sequential)] public struct CommandBufferBeginInfo { public int sType; public void* pNext; public uint flags; public void* pInheritanceInfo; }
    [StructLayout(LayoutKind.Sequential)] public struct BufferCopy { public ulong srcOffset; public ulong dstOffset; public ulong size; }
    [StructLayout(LayoutKind.Sequential)] public struct MemoryBarrier { public int sType; public void* pNext; public uint srcAccessMask; public uint dstAccessMask; }
    [StructLayout(LayoutKind.Sequential)] public struct SubmitInfo { public int sType; public void* pNext; public uint waitSemaphoreCount; public ulong* pWaitSemaphores; public uint* pWaitDstStageMask; public uint commandBufferCount; public IntPtr* pCommandBuffers; public uint signalSemaphoreCount; public ulong* pSignalSemaphores; }
    [StructLayout(LayoutKind.Sequential)] public struct TimelineSemaphoreSubmitInfo { public int sType; public void* pNext; public uint waitSemaphoreValueCount; public ulong* pWaitSemaphoreValues; public uint signalSemaphoreValueCount; public ulong* pSignalSemaphoreValues; }
    [StructLayout(LayoutKind.Sequential)] public struct SemaphoreTypeCreateInfo { public int sType; public void* pNext; public int semaphoreType; public ulong initialValue; }
    [StructLayout(LayoutKind.Sequential)] public struct SemaphoreCreateInfo { public int sType; public void* pNext; public uint flags; }
    [StructLayout(LayoutKind.Sequential)] public struct FenceCreateInfo { public int sType; public void* pNext; public uint flags; }
    [StructLayout(LayoutKind.Sequential)] public struct SemaphoreWaitInfo { public int sType; public void* pNext; public uint flags; public uint semaphoreCount; public ulong* pSemaphores; public ulong* pValues; }
    [StructLayout(LayoutKind.Sequential)] public struct SemaphoreSignalInfo { public int sType; public void* pNext; public ulong semaphore; public ulong value; }

    // Compute pipelines (for the in-shader polling test)
    public const int ST_SHADER_MODULE_CREATE_INFO = 16, ST_PIPELINE_SHADER_STAGE_CREATE_INFO = 18, ST_COMPUTE_PIPELINE_CREATE_INFO = 29,
        ST_PIPELINE_LAYOUT_CREATE_INFO = 30, ST_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32, ST_DESCRIPTOR_POOL_CREATE_INFO = 33,
        ST_DESCRIPTOR_SET_ALLOCATE_INFO = 34, ST_WRITE_DESCRIPTOR_SET = 35;
    public const int DESCRIPTOR_STORAGE_BUFFER = 7, BIND_POINT_COMPUTE = 1;
    public const uint STAGE_COMPUTE_SHADER = 0x800, SHADER_STAGE_COMPUTE = 0x20;

    [StructLayout(LayoutKind.Sequential)] public struct ShaderModuleCreateInfo { public int sType; public void* pNext; public uint flags; public nuint codeSize; public uint* pCode; }
    [StructLayout(LayoutKind.Sequential)] public struct DescriptorSetLayoutBinding { public uint binding; public int descriptorType; public uint descriptorCount; public uint stageFlags; public void* pImmutableSamplers; }
    [StructLayout(LayoutKind.Sequential)] public struct DescriptorSetLayoutCreateInfo { public int sType; public void* pNext; public uint flags; public uint bindingCount; public DescriptorSetLayoutBinding* pBindings; }
    [StructLayout(LayoutKind.Sequential)] public struct PipelineLayoutCreateInfo { public int sType; public void* pNext; public uint flags; public uint setLayoutCount; public ulong* pSetLayouts; public uint pushConstantRangeCount; public void* pPushConstantRanges; }
    [StructLayout(LayoutKind.Sequential)] public struct PipelineShaderStageCreateInfo { public int sType; public void* pNext; public uint flags; public uint stage; public ulong module; public byte* pName; public void* pSpecializationInfo; }
    [StructLayout(LayoutKind.Sequential)] public struct ComputePipelineCreateInfo { public int sType; public void* pNext; public uint flags; public PipelineShaderStageCreateInfo stage; public ulong layout; public ulong basePipelineHandle; public int basePipelineIndex; }
    [StructLayout(LayoutKind.Sequential)] public struct DescriptorPoolSize { public int type; public uint descriptorCount; }
    [StructLayout(LayoutKind.Sequential)] public struct DescriptorPoolCreateInfo { public int sType; public void* pNext; public uint flags; public uint maxSets; public uint poolSizeCount; public DescriptorPoolSize* pPoolSizes; }
    [StructLayout(LayoutKind.Sequential)] public struct DescriptorSetAllocateInfo { public int sType; public void* pNext; public ulong descriptorPool; public uint descriptorSetCount; public ulong* pSetLayouts; }
    [StructLayout(LayoutKind.Sequential)] public struct DescriptorBufferInfo { public ulong buffer; public ulong offset; public ulong range; }
    [StructLayout(LayoutKind.Sequential)] public struct WriteDescriptorSet { public int sType; public void* pNext; public ulong dstSet; public uint dstBinding; public uint dstArrayElement; public uint descriptorCount; public int descriptorType; public void* pImageInfo; public DescriptorBufferInfo* pBufferInfo; public void* pTexelBufferView; }

    [DllImport(Lib)] public static extern int vkCreateInstance(InstanceCreateInfo* ci, void* alloc, IntPtr* instance);
    [DllImport(Lib)] public static extern void vkDestroyInstance(IntPtr instance, void* alloc);
    [DllImport(Lib)] public static extern int vkEnumeratePhysicalDevices(IntPtr instance, uint* count, IntPtr* devices);
    [DllImport(Lib)] public static extern void vkGetPhysicalDeviceProperties(IntPtr pd, byte* props);
    [DllImport(Lib)] public static extern void vkGetPhysicalDeviceQueueFamilyProperties(IntPtr pd, uint* count, QueueFamilyProperties* props);
    [DllImport(Lib)] public static extern void vkGetPhysicalDeviceMemoryProperties(IntPtr pd, byte* props);
    [DllImport(Lib)] public static extern int vkCreateDevice(IntPtr pd, DeviceCreateInfo* ci, void* alloc, IntPtr* device);
    [DllImport(Lib)] public static extern IntPtr vkGetDeviceProcAddr(IntPtr device, byte* name);

    public static void Check(int r, string what)
    {
        if (r != SUCCESS) throw new InvalidOperationException($"{what} failed with VkResult {r}");
    }
}

/// <summary>A buffer bound to its own allocation, optionally persistently mapped.</summary>
unsafe sealed class VkBuf
{
    public ulong Handle, Memory, Size;
    public uint MemType;
    public byte* Mapped;
}

/// <summary>One device, one queue, and the device-level entry points the tests use.</summary>
unsafe sealed class VkContext : IDisposable
{
    public IntPtr Instance, Phys, Device, Queue;
    public uint Family, ApiVersion, DriverVersion, VendorId, DeviceId;
    public int DeviceType;
    public string Name = "";
    public uint FamilyFlags;
    public readonly List<(uint flags, uint heap)> MemTypes = new();
    public readonly List<(ulong size, uint flags)> Heaps = new();
    ulong _pool;

    public delegate* unmanaged<IntPtr, uint, uint, IntPtr*, void> GetDeviceQueue;
    public delegate* unmanaged<IntPtr, Vk.BufferCreateInfo*, void*, ulong*, int> CreateBuffer;
    public delegate* unmanaged<IntPtr, ulong, Vk.MemoryRequirements*, void> GetBufferMemoryRequirements;
    public delegate* unmanaged<IntPtr, Vk.MemoryAllocateInfo*, void*, ulong*, int> AllocateMemory;
    public delegate* unmanaged<IntPtr, ulong, ulong, ulong, int> BindBufferMemory;
    public delegate* unmanaged<IntPtr, ulong, ulong, ulong, uint, void**, int> MapMemory;
    public delegate* unmanaged<IntPtr, Vk.CommandPoolCreateInfo*, void*, ulong*, int> CreateCommandPool;
    public delegate* unmanaged<IntPtr, Vk.CommandBufferAllocateInfo*, IntPtr*, int> AllocateCommandBuffers;
    public delegate* unmanaged<IntPtr, Vk.CommandBufferBeginInfo*, int> BeginCommandBuffer;
    public delegate* unmanaged<IntPtr, int> EndCommandBuffer;
    public delegate* unmanaged<IntPtr, ulong, ulong, uint, Vk.BufferCopy*, void> CmdCopyBuffer;
    public delegate* unmanaged<IntPtr, ulong, ulong, ulong, void*, void> CmdUpdateBuffer;
    public delegate* unmanaged<IntPtr, uint, uint, uint, uint, Vk.MemoryBarrier*, uint, void*, uint, void*, void> CmdPipelineBarrier;
    public delegate* unmanaged<IntPtr, uint, Vk.SubmitInfo*, ulong, int> QueueSubmit;
    public delegate* unmanaged<IntPtr, int> QueueWaitIdle;
    public delegate* unmanaged<IntPtr, int> DeviceWaitIdle;
    public delegate* unmanaged<IntPtr, Vk.FenceCreateInfo*, void*, ulong*, int> CreateFence;
    public delegate* unmanaged<IntPtr, uint, ulong*, uint, ulong, int> WaitForFences;
    public delegate* unmanaged<IntPtr, uint, ulong*, int> ResetFences;
    public delegate* unmanaged<IntPtr, ulong, int> GetFenceStatus;
    public delegate* unmanaged<IntPtr, Vk.SemaphoreCreateInfo*, void*, ulong*, int> CreateSemaphore;
    public delegate* unmanaged<IntPtr, Vk.SemaphoreWaitInfo*, ulong, int> WaitSemaphores;
    public delegate* unmanaged<IntPtr, Vk.SemaphoreSignalInfo*, int> SignalSemaphore;
    public delegate* unmanaged<IntPtr, ulong, ulong*, int> GetSemaphoreCounterValue;
    public delegate* unmanaged<IntPtr, void*, void> DestroyDevice;
    public delegate* unmanaged<IntPtr, Vk.ShaderModuleCreateInfo*, void*, ulong*, int> CreateShaderModule;
    public delegate* unmanaged<IntPtr, Vk.DescriptorSetLayoutCreateInfo*, void*, ulong*, int> CreateDescriptorSetLayout;
    public delegate* unmanaged<IntPtr, Vk.PipelineLayoutCreateInfo*, void*, ulong*, int> CreatePipelineLayout;
    public delegate* unmanaged<IntPtr, ulong, uint, Vk.ComputePipelineCreateInfo*, void*, ulong*, int> CreateComputePipelines;
    public delegate* unmanaged<IntPtr, Vk.DescriptorPoolCreateInfo*, void*, ulong*, int> CreateDescriptorPool;
    public delegate* unmanaged<IntPtr, Vk.DescriptorSetAllocateInfo*, ulong*, int> AllocateDescriptorSets;
    public delegate* unmanaged<IntPtr, uint, Vk.WriteDescriptorSet*, uint, void*, void> UpdateDescriptorSets;
    public delegate* unmanaged<IntPtr, int, ulong, void> CmdBindPipeline;
    public delegate* unmanaged<IntPtr, int, ulong, uint, uint, ulong*, uint, uint*, void> CmdBindDescriptorSets;
    public delegate* unmanaged<IntPtr, uint, uint, uint, void> CmdDispatch;

    public static VkContext Create(string nameFilter, int forcedIndex)
    {
        var c = new VkContext();
        c.Init(nameFilter, forcedIndex);
        return c;
    }

    void Init(string nameFilter, int forcedIndex)
    {
        byte[] appName = Encoding.ASCII.GetBytes("vram-killtests\0");
        IntPtr inst;
        fixed (byte* pName = appName)
        {
            var app = new Vk.ApplicationInfo { sType = Vk.ST_APPLICATION_INFO, pApplicationName = pName, pEngineName = pName, apiVersion = Vk.API_1_3 };
            var ci = new Vk.InstanceCreateInfo { sType = Vk.ST_INSTANCE_CREATE_INFO, pApplicationInfo = &app };
            Vk.Check(Vk.vkCreateInstance(&ci, null, &inst), "vkCreateInstance");
        }
        Instance = inst;

        uint count = 0;
        Vk.Check(Vk.vkEnumeratePhysicalDevices(Instance, &count, null), "vkEnumeratePhysicalDevices");
        if (count == 0) throw new InvalidOperationException("No Vulkan devices found.");
        var devs = new IntPtr[count];
        fixed (IntPtr* pd = devs) Vk.Check(Vk.vkEnumeratePhysicalDevices(Instance, &count, pd), "vkEnumeratePhysicalDevices");

        // Pick: forced index, else first name match, else first discrete GPU, else device 0.
        int chosen = -1, firstDiscrete = -1;
        byte* props = stackalloc byte[2048];
        for (int i = 0; i < count; i++)
        {
            new Span<byte>(props, 2048).Clear();
            Vk.vkGetPhysicalDeviceProperties(devs[i], props);
            int type = *(int*)(props + 16);
            string name = ReadCString(props + 20, 256);
            if (forcedIndex == i) chosen = i;
            if (chosen < 0 && forcedIndex < 0 && !string.IsNullOrEmpty(nameFilter) && name.Contains(nameFilter, StringComparison.OrdinalIgnoreCase)) chosen = i;
            if (firstDiscrete < 0 && type == 2) firstDiscrete = i;
        }
        if (chosen < 0) chosen = firstDiscrete >= 0 ? firstDiscrete : 0;
        Phys = devs[chosen];

        new Span<byte>(props, 2048).Clear();
        Vk.vkGetPhysicalDeviceProperties(Phys, props);
        ApiVersion = *(uint*)(props + 0);
        DriverVersion = *(uint*)(props + 4);
        VendorId = *(uint*)(props + 8);
        DeviceId = *(uint*)(props + 12);
        DeviceType = *(int*)(props + 16);
        Name = ReadCString(props + 20, 256);

        // Memory properties: memoryTypeCount @0, 32 x {flags, heap} @4, heapCount @260, 16 x {u64 size, u32 flags, pad} @264.
        byte* mp = stackalloc byte[1024];
        new Span<byte>(mp, 1024).Clear();
        Vk.vkGetPhysicalDeviceMemoryProperties(Phys, mp);
        uint typeCount = *(uint*)mp;
        for (int i = 0; i < typeCount; i++) MemTypes.Add((*(uint*)(mp + 4 + i * 8), *(uint*)(mp + 8 + i * 8)));
        uint heapCount = *(uint*)(mp + 260);
        for (int i = 0; i < heapCount; i++) Heaps.Add((*(ulong*)(mp + 264 + i * 16), *(uint*)(mp + 272 + i * 16)));

        // Queue family: the first one with compute (what llama.cpp's Vulkan backend computes on).
        uint qfCount = 0;
        Vk.vkGetPhysicalDeviceQueueFamilyProperties(Phys, &qfCount, null);
        var qfs = new Vk.QueueFamilyProperties[qfCount];
        fixed (Vk.QueueFamilyProperties* pq = qfs) Vk.vkGetPhysicalDeviceQueueFamilyProperties(Phys, &qfCount, pq);
        int fam = -1;
        for (int i = 0; i < qfCount; i++) if ((qfs[i].queueFlags & Vk.QUEUE_COMPUTE) != 0) { fam = i; break; }
        if (fam < 0) throw new InvalidOperationException("No compute queue family.");
        Family = (uint)fam;
        FamilyFlags = qfs[fam].queueFlags;

        float prio = 1.0f;
        var qci = new Vk.DeviceQueueCreateInfo { sType = Vk.ST_DEVICE_QUEUE_CREATE_INFO, queueFamilyIndex = Family, queueCount = 1, pQueuePriorities = &prio };
        var tl = new Vk.TimelineFeatures { sType = Vk.ST_TIMELINE_FEATURES, timelineSemaphore = 1 };
        var dci = new Vk.DeviceCreateInfo { sType = Vk.ST_DEVICE_CREATE_INFO, pNext = &tl, queueCreateInfoCount = 1, pQueueCreateInfos = &qci };
        IntPtr dev;
        Vk.Check(Vk.vkCreateDevice(Phys, &dci, null, &dev), "vkCreateDevice");
        Device = dev;

        GetDeviceQueue = (delegate* unmanaged<IntPtr, uint, uint, IntPtr*, void>)Load("vkGetDeviceQueue");
        CreateBuffer = (delegate* unmanaged<IntPtr, Vk.BufferCreateInfo*, void*, ulong*, int>)Load("vkCreateBuffer");
        GetBufferMemoryRequirements = (delegate* unmanaged<IntPtr, ulong, Vk.MemoryRequirements*, void>)Load("vkGetBufferMemoryRequirements");
        AllocateMemory = (delegate* unmanaged<IntPtr, Vk.MemoryAllocateInfo*, void*, ulong*, int>)Load("vkAllocateMemory");
        BindBufferMemory = (delegate* unmanaged<IntPtr, ulong, ulong, ulong, int>)Load("vkBindBufferMemory");
        MapMemory = (delegate* unmanaged<IntPtr, ulong, ulong, ulong, uint, void**, int>)Load("vkMapMemory");
        CreateCommandPool = (delegate* unmanaged<IntPtr, Vk.CommandPoolCreateInfo*, void*, ulong*, int>)Load("vkCreateCommandPool");
        AllocateCommandBuffers = (delegate* unmanaged<IntPtr, Vk.CommandBufferAllocateInfo*, IntPtr*, int>)Load("vkAllocateCommandBuffers");
        BeginCommandBuffer = (delegate* unmanaged<IntPtr, Vk.CommandBufferBeginInfo*, int>)Load("vkBeginCommandBuffer");
        EndCommandBuffer = (delegate* unmanaged<IntPtr, int>)Load("vkEndCommandBuffer");
        CmdCopyBuffer = (delegate* unmanaged<IntPtr, ulong, ulong, uint, Vk.BufferCopy*, void>)Load("vkCmdCopyBuffer");
        CmdUpdateBuffer = (delegate* unmanaged<IntPtr, ulong, ulong, ulong, void*, void>)Load("vkCmdUpdateBuffer");
        CmdPipelineBarrier = (delegate* unmanaged<IntPtr, uint, uint, uint, uint, Vk.MemoryBarrier*, uint, void*, uint, void*, void>)Load("vkCmdPipelineBarrier");
        QueueSubmit = (delegate* unmanaged<IntPtr, uint, Vk.SubmitInfo*, ulong, int>)Load("vkQueueSubmit");
        QueueWaitIdle = (delegate* unmanaged<IntPtr, int>)Load("vkQueueWaitIdle");
        DeviceWaitIdle = (delegate* unmanaged<IntPtr, int>)Load("vkDeviceWaitIdle");
        CreateFence = (delegate* unmanaged<IntPtr, Vk.FenceCreateInfo*, void*, ulong*, int>)Load("vkCreateFence");
        WaitForFences = (delegate* unmanaged<IntPtr, uint, ulong*, uint, ulong, int>)Load("vkWaitForFences");
        ResetFences = (delegate* unmanaged<IntPtr, uint, ulong*, int>)Load("vkResetFences");
        GetFenceStatus = (delegate* unmanaged<IntPtr, ulong, int>)Load("vkGetFenceStatus");
        CreateSemaphore = (delegate* unmanaged<IntPtr, Vk.SemaphoreCreateInfo*, void*, ulong*, int>)Load("vkCreateSemaphore");
        WaitSemaphores = (delegate* unmanaged<IntPtr, Vk.SemaphoreWaitInfo*, ulong, int>)Load("vkWaitSemaphores");
        SignalSemaphore = (delegate* unmanaged<IntPtr, Vk.SemaphoreSignalInfo*, int>)Load("vkSignalSemaphore");
        GetSemaphoreCounterValue = (delegate* unmanaged<IntPtr, ulong, ulong*, int>)Load("vkGetSemaphoreCounterValue");
        DestroyDevice = (delegate* unmanaged<IntPtr, void*, void>)Load("vkDestroyDevice");
        CreateShaderModule = (delegate* unmanaged<IntPtr, Vk.ShaderModuleCreateInfo*, void*, ulong*, int>)Load("vkCreateShaderModule");
        CreateDescriptorSetLayout = (delegate* unmanaged<IntPtr, Vk.DescriptorSetLayoutCreateInfo*, void*, ulong*, int>)Load("vkCreateDescriptorSetLayout");
        CreatePipelineLayout = (delegate* unmanaged<IntPtr, Vk.PipelineLayoutCreateInfo*, void*, ulong*, int>)Load("vkCreatePipelineLayout");
        CreateComputePipelines = (delegate* unmanaged<IntPtr, ulong, uint, Vk.ComputePipelineCreateInfo*, void*, ulong*, int>)Load("vkCreateComputePipelines");
        CreateDescriptorPool = (delegate* unmanaged<IntPtr, Vk.DescriptorPoolCreateInfo*, void*, ulong*, int>)Load("vkCreateDescriptorPool");
        AllocateDescriptorSets = (delegate* unmanaged<IntPtr, Vk.DescriptorSetAllocateInfo*, ulong*, int>)Load("vkAllocateDescriptorSets");
        UpdateDescriptorSets = (delegate* unmanaged<IntPtr, uint, Vk.WriteDescriptorSet*, uint, void*, void>)Load("vkUpdateDescriptorSets");
        CmdBindPipeline = (delegate* unmanaged<IntPtr, int, ulong, void>)Load("vkCmdBindPipeline");
        CmdBindDescriptorSets = (delegate* unmanaged<IntPtr, int, ulong, uint, uint, ulong*, uint, uint*, void>)Load("vkCmdBindDescriptorSets");
        CmdDispatch = (delegate* unmanaged<IntPtr, uint, uint, uint, void>)Load("vkCmdDispatch");

        IntPtr q;
        GetDeviceQueue(Device, Family, 0, &q);
        Queue = q;

        var pci = new Vk.CommandPoolCreateInfo { sType = Vk.ST_COMMAND_POOL_CREATE_INFO, queueFamilyIndex = Family };
        ulong pool;
        Vk.Check(CreateCommandPool(Device, &pci, null, &pool), "vkCreateCommandPool");
        _pool = pool;
    }

    IntPtr Load(string name)
    {
        byte[] b = Encoding.ASCII.GetBytes(name + "\0");
        IntPtr f;
        fixed (byte* p = b) f = Vk.vkGetDeviceProcAddr(Device, p);
        if (f == IntPtr.Zero) throw new InvalidOperationException("Missing Vulkan entry point " + name);
        return f;
    }

    static string ReadCString(byte* p, int max)
    {
        int n = 0;
        while (n < max && p[n] != 0) n++;
        return Encoding.UTF8.GetString(p, n);
    }

    public string ApiString => $"{ApiVersion >> 22}.{(ApiVersion >> 12) & 0x3FF}.{ApiVersion & 0xFFF}";

    /// <summary>Best memory type: has all `required` bits, none of `forbidden`, most of `preferred`.</summary>
    public int FindMemType(uint typeBits, uint required, uint forbidden, uint preferred)
    {
        int best = -1, bestScore = -1;
        for (int i = 0; i < MemTypes.Count; i++)
        {
            if ((typeBits & (1u << i)) == 0) continue;
            uint f = MemTypes[i].flags;
            if ((f & required) != required || (f & forbidden) != 0) continue;
            int score = System.Numerics.BitOperations.PopCount(f & preferred);
            if (score > bestScore) { best = i; bestScore = score; }
        }
        return best;
    }

    /// <summary>Creates a buffer with its own allocation. Returns null if no memory type fits.</summary>
    public VkBuf CreateBuf(ulong size, uint required, uint forbidden, uint preferred, bool map)
    {
        var bci = new Vk.BufferCreateInfo
        {
            sType = Vk.ST_BUFFER_CREATE_INFO, size = size,
            usage = Vk.BUF_TRANSFER_SRC | Vk.BUF_TRANSFER_DST | Vk.BUF_STORAGE,
        };
        ulong buf;
        Vk.Check(CreateBuffer(Device, &bci, null, &buf), "vkCreateBuffer");
        Vk.MemoryRequirements req;
        GetBufferMemoryRequirements(Device, buf, &req);
        int mt = FindMemType(req.memoryTypeBits, required, forbidden, preferred);
        if (mt < 0) return null;
        var mai = new Vk.MemoryAllocateInfo { sType = Vk.ST_MEMORY_ALLOCATE_INFO, allocationSize = req.size, memoryTypeIndex = (uint)mt };
        ulong mem;
        int r = AllocateMemory(Device, &mai, null, &mem);
        if (r != Vk.SUCCESS) return null;
        Vk.Check(BindBufferMemory(Device, buf, mem, 0), "vkBindBufferMemory");
        var b = new VkBuf { Handle = buf, Memory = mem, Size = size, MemType = (uint)mt };
        if (map)
        {
            void* p;
            Vk.Check(MapMemory(Device, mem, 0, ulong.MaxValue, 0, &p), "vkMapMemory");
            b.Mapped = (byte*)p;
        }
        return b;
    }

    public IntPtr NewCommandBuffer()
    {
        var ai = new Vk.CommandBufferAllocateInfo { sType = Vk.ST_COMMAND_BUFFER_ALLOCATE_INFO, commandPool = _pool, level = 0, commandBufferCount = 1 };
        IntPtr cb;
        Vk.Check(AllocateCommandBuffers(Device, &ai, &cb), "vkAllocateCommandBuffers");
        return cb;
    }

    public void Begin(IntPtr cb)
    {
        var bi = new Vk.CommandBufferBeginInfo { sType = Vk.ST_COMMAND_BUFFER_BEGIN_INFO };
        Vk.Check(BeginCommandBuffer(cb, &bi), "vkBeginCommandBuffer");
    }

    public void End(IntPtr cb) => Vk.Check(EndCommandBuffer(cb), "vkEndCommandBuffer");

    public void Copy(IntPtr cb, VkBuf src, VkBuf dst, ulong size, ulong srcOff = 0, ulong dstOff = 0)
    {
        var region = new Vk.BufferCopy { srcOffset = srcOff, dstOffset = dstOff, size = size };
        CmdCopyBuffer(cb, src.Handle, dst.Handle, 1, &region);
    }

    public void Barrier(IntPtr cb, uint srcStage, uint dstStage, uint srcAccess, uint dstAccess)
    {
        var mb = new Vk.MemoryBarrier { sType = Vk.ST_MEMORY_BARRIER, srcAccessMask = srcAccess, dstAccessMask = dstAccess };
        CmdPipelineBarrier(cb, srcStage, dstStage, 0, 1, &mb, 0, null, 0, null);
    }

    public ulong NewFence()
    {
        var fci = new Vk.FenceCreateInfo { sType = Vk.ST_FENCE_CREATE_INFO };
        ulong f;
        Vk.Check(CreateFence(Device, &fci, null, &f), "vkCreateFence");
        return f;
    }

    public ulong NewTimeline(ulong initial)
    {
        var tci = new Vk.SemaphoreTypeCreateInfo { sType = Vk.ST_SEMAPHORE_TYPE_CREATE_INFO, semaphoreType = 1, initialValue = initial };
        var sci = new Vk.SemaphoreCreateInfo { sType = Vk.ST_SEMAPHORE_CREATE_INFO, pNext = &tci };
        ulong s;
        Vk.Check(CreateSemaphore(Device, &sci, null, &s), "vkCreateSemaphore(timeline)");
        return s;
    }

    /// <summary>Submits one command buffer (or none), optionally waiting on and/or signaling timeline values.</summary>
    public int Submit(IntPtr cb, ulong fence, ulong waitSem = 0, ulong waitVal = 0, ulong sigSem = 0, ulong sigVal = 0)
    {
        IntPtr cbLocal = cb;
        ulong ws = waitSem, wv = waitVal, ss = sigSem, sv = sigVal;
        uint stage = Vk.STAGE_ALL;
        var si = new Vk.SubmitInfo { sType = Vk.ST_SUBMIT_INFO, commandBufferCount = cb == IntPtr.Zero ? 0u : 1u, pCommandBuffers = &cbLocal };
        Vk.TimelineSemaphoreSubmitInfo ti = default;
        if (waitSem != 0 || sigSem != 0)
        {
            ti.sType = Vk.ST_TIMELINE_SEMAPHORE_SUBMIT_INFO;
            if (waitSem != 0)
            {
                si.waitSemaphoreCount = 1; si.pWaitSemaphores = &ws; si.pWaitDstStageMask = &stage;
                ti.waitSemaphoreValueCount = 1; ti.pWaitSemaphoreValues = &wv;
            }
            if (sigSem != 0)
            {
                si.signalSemaphoreCount = 1; si.pSignalSemaphores = &ss;
                ti.signalSemaphoreValueCount = 1; ti.pSignalSemaphoreValues = &sv;
            }
            si.pNext = &ti;
        }
        return QueueSubmit(Queue, 1, &si, fence);
    }

    public void WaitFence(ulong fence, bool spin)
    {
        ulong f = fence;
        if (spin)
        {
            while (GetFenceStatus(Device, f) == Vk.NOT_READY) { }
        }
        else
        {
            int r = WaitForFences(Device, 1, &f, 1, 5_000_000_000UL);
            if (r != Vk.SUCCESS) throw new InvalidOperationException("vkWaitForFences returned " + r);
        }
        Vk.Check(ResetFences(Device, 1, &f), "vkResetFences");
    }

    public void Signal(ulong sem, ulong value)
    {
        var si = new Vk.SemaphoreSignalInfo { sType = Vk.ST_SEMAPHORE_SIGNAL_INFO, semaphore = sem, value = value };
        Vk.Check(SignalSemaphore(Device, &si), "vkSignalSemaphore");
    }

    public ulong Counter(ulong sem)
    {
        ulong v;
        GetSemaphoreCounterValue(Device, sem, &v);
        return v;
    }

    public void WaitTimeline(ulong sem, ulong value)
    {
        ulong s = sem, v = value;
        var wi = new Vk.SemaphoreWaitInfo { sType = Vk.ST_SEMAPHORE_WAIT_INFO, semaphoreCount = 1, pSemaphores = &s, pValues = &v };
        int r = WaitSemaphores(Device, &wi, 5_000_000_000UL);
        if (r != Vk.SUCCESS) throw new InvalidOperationException("vkWaitSemaphores returned " + r);
    }

    /// <summary>A compute pipeline over storage buffers at bindings 0..n-1 of set 0, with its descriptor set bound to the given buffers.</summary>
    public (ulong pipeline, ulong layout, ulong set) ComputePipeline(uint[] spirv, VkBuf[] buffers)
    {
        int n = buffers.Length;
        ulong module;
        fixed (uint* code = spirv)
        {
            var smci = new Vk.ShaderModuleCreateInfo { sType = Vk.ST_SHADER_MODULE_CREATE_INFO, codeSize = (nuint)(spirv.Length * 4), pCode = code };
            Vk.Check(CreateShaderModule(Device, &smci, null, &module), "vkCreateShaderModule");
        }
        var bindings = stackalloc Vk.DescriptorSetLayoutBinding[n];
        for (int i = 0; i < n; i++)
            bindings[i] = new Vk.DescriptorSetLayoutBinding { binding = (uint)i, descriptorType = Vk.DESCRIPTOR_STORAGE_BUFFER, descriptorCount = 1, stageFlags = Vk.SHADER_STAGE_COMPUTE };
        var dslci = new Vk.DescriptorSetLayoutCreateInfo { sType = Vk.ST_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, bindingCount = (uint)n, pBindings = bindings };
        ulong dsl;
        Vk.Check(CreateDescriptorSetLayout(Device, &dslci, null, &dsl), "vkCreateDescriptorSetLayout");
        var plci = new Vk.PipelineLayoutCreateInfo { sType = Vk.ST_PIPELINE_LAYOUT_CREATE_INFO, setLayoutCount = 1, pSetLayouts = &dsl };
        ulong layout;
        Vk.Check(CreatePipelineLayout(Device, &plci, null, &layout), "vkCreatePipelineLayout");
        byte[] entry = Encoding.ASCII.GetBytes("main\0");
        ulong pipe;
        fixed (byte* pe = entry)
        {
            var cpci = new Vk.ComputePipelineCreateInfo
            {
                sType = Vk.ST_COMPUTE_PIPELINE_CREATE_INFO, layout = layout, basePipelineIndex = -1,
                stage = new Vk.PipelineShaderStageCreateInfo { sType = Vk.ST_PIPELINE_SHADER_STAGE_CREATE_INFO, stage = Vk.SHADER_STAGE_COMPUTE, module = module, pName = pe },
            };
            Vk.Check(CreateComputePipelines(Device, 0, 1, &cpci, null, &pipe), "vkCreateComputePipelines");
        }
        var ps = new Vk.DescriptorPoolSize { type = Vk.DESCRIPTOR_STORAGE_BUFFER, descriptorCount = (uint)n };
        var dpci = new Vk.DescriptorPoolCreateInfo { sType = Vk.ST_DESCRIPTOR_POOL_CREATE_INFO, maxSets = 1, poolSizeCount = 1, pPoolSizes = &ps };
        ulong pool;
        Vk.Check(CreateDescriptorPool(Device, &dpci, null, &pool), "vkCreateDescriptorPool");
        var dsai = new Vk.DescriptorSetAllocateInfo { sType = Vk.ST_DESCRIPTOR_SET_ALLOCATE_INFO, descriptorPool = pool, descriptorSetCount = 1, pSetLayouts = &dsl };
        ulong set;
        Vk.Check(AllocateDescriptorSets(Device, &dsai, &set), "vkAllocateDescriptorSets");
        var infos = stackalloc Vk.DescriptorBufferInfo[n];
        var writes = stackalloc Vk.WriteDescriptorSet[n];
        for (int i = 0; i < n; i++)
        {
            infos[i] = new Vk.DescriptorBufferInfo { buffer = buffers[i].Handle, offset = 0, range = ulong.MaxValue };
            writes[i] = new Vk.WriteDescriptorSet { sType = Vk.ST_WRITE_DESCRIPTOR_SET, dstSet = set, dstBinding = (uint)i, descriptorCount = 1, descriptorType = Vk.DESCRIPTOR_STORAGE_BUFFER, pBufferInfo = &infos[i] };
        }
        UpdateDescriptorSets(Device, (uint)n, writes, 0, null);
        return (pipe, layout, set);
    }

    public void Dispatch(IntPtr cb, ulong pipeline, ulong layout, ulong set, uint x)
    {
        ulong s = set;
        CmdBindPipeline(cb, Vk.BIND_POINT_COMPUTE, pipeline);
        CmdBindDescriptorSets(cb, Vk.BIND_POINT_COMPUTE, layout, 0, 1, &s, 0, null);
        CmdDispatch(cb, x, 1, 1);
    }

    public void Dispose()
    {
        if (Device != IntPtr.Zero)
        {
            DeviceWaitIdle(Device);
            DestroyDevice(Device, null);
            Device = IntPtr.Zero;
        }
        if (Instance != IntPtr.Zero)
        {
            Vk.vkDestroyInstance(Instance, null);
            Instance = IntPtr.Zero;
        }
    }
}
