using System;
using System.IO;
using System.Text;
using Glacier.ML.Clustering;
using Glacier.ML.Core;
using Glacier.ML.Serialization;
using Glacier.ML.Trees;
using Xunit;

namespace Glacier.ML.Tests;

public sealed class SecurityAndRobustnessTests
{
    [Fact]
    public void GlacierModelSerializer_Rejects_Oversized_Array_And_Cyclic_DecisionTree()
    {
        // Oversized float array in LinearRegression
        using (var ms = new MemoryStream())
        using (var bw = new BinaryWriter(ms, Encoding.UTF8, leaveOpen: true))
        {
            bw.Write(0x52434C47u); // "GLCR"
            bw.Write(2);           // format version
            bw.Write((byte)1);     // ModelKind.LinearRegression
            bw.Write(0.1f);        // alpha
            bw.Write(true);        // fitIntercept
            bw.Write(0);           // target
            bw.Write(1);           // nFeatures
            bw.Write(0f);          // intercept
            bw.Write(int.MaxValue / 2); // malicious length
            bw.Flush();
            ms.Position = 0;

            Assert.Throws<InvalidDataException>(() => GlacierModelSerializer.LoadLinearRegression(ms));
        }

        // Cyclic 2-node decision tree (node 0 -> left=1 -> left=0)
        using (var ms = new MemoryStream())
        using (var bw = new BinaryWriter(ms, Encoding.UTF8, leaveOpen: true))
        {
            bw.Write(0x52434C47u);
            bw.Write(2);
            bw.Write((byte)4); // ModelKind.DecisionTree
            bw.Write(3);       // maxDepth
            bw.Write(2);       // minSamplesSplit
            bw.Write(2);       // nFeatures
            bw.Write(2);       // node count
            // Node 0 -> left=1, right=1
            bw.Write(0); bw.Write(0.5f); bw.Write(1); bw.Write(1); bw.Write(0f); bw.Write(false);
            // Node 1 -> left=0 (cycle!), right=0
            bw.Write(0); bw.Write(0.2f); bw.Write(0); bw.Write(0); bw.Write(0f); bw.Write(false);
            bw.Flush();
            ms.Position = 0;

            Assert.Throws<InvalidDataException>(() => GlacierModelSerializer.LoadDecisionTree(ms));
        }
    }

    [Fact]
    public void FeatureMatrix_Enforces_Bounds_And_Disposed_State()
    {
        var fm = new FeatureMatrix(4, 3);
        Assert.Throws<ArgumentOutOfRangeException>(() => fm.GetValue(-1, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => fm.GetValue(4, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => fm.GetValue(0, 3));
        Assert.Throws<ArgumentOutOfRangeException>(() => fm.SetValue(4, 0, 1f));
        Assert.Throws<ArgumentOutOfRangeException>(() => fm.SetValue(0, -1, 1f));

        fm.Dispose();
        Assert.True(fm.IsDisposed);
        Assert.Throws<ObjectDisposedException>(() => fm.GetValue(0, 0));
        Assert.Throws<ObjectDisposedException>(() => fm.SetValue(0, 0, 1f));
        Assert.Throws<ObjectDisposedException>(() => fm.GetRow(0));
    }

    [Fact]
    public void HistogramKernels_BuildGradientHessianHistogram_Validates_Bounds()
    {
        byte[] bins = [0, 1, 2, 3];
        double[] grad = [1, 2, 3, 4];
        double[] hess = [1, 1, 1, 1];
        int[] orderBad = [0, 1, 99, 3];
        double[] outG = new double[256];
        double[] outH = new double[256];
        int[] outC = new int[256];

        Assert.Throws<ArgumentException>(() =>
            HistogramKernels.BuildGradientHessianHistogram(bins, grad, hess, [0, 1], 0, 2, new double[16], outH, outC));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            HistogramKernels.BuildGradientHessianHistogram(bins, grad, hess, [0, 1], 0, 4, outG, outH, outC));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            HistogramKernels.BuildGradientHessianHistogram(bins, grad, hess, orderBad, 0, 4, outG, outH, outC));
    }

    [Fact]
    public void Hdbscan_Handles_Small_And_Skewed_Datasets_Cleanly()
    {
        using var fm = new FeatureMatrix(40, 2);
        for (int i = 0; i < 40; i++)
        {
            fm.SetValue(i, 0, i < 20 ? i * 0.1f : 50f + (i - 20) * 0.1f);
            fm.SetValue(i, 1, 0f);
        }

        var model = new Hdbscan(minClusterSize: 5, target: GpuTarget.Cpu);
        model.Fit(fm);
        Assert.Equal(40, model.Labels.Length);
        Assert.True(model.ClusterCount >= 1);
    }
}
