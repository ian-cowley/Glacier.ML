using System;
using System.Runtime.CompilerServices;

namespace Glacier.ML.Linear;

/// <summary>
/// Shared double-precision two-loop L-BFGS optimizer with Armijo backtracking line search
/// for smooth convex linear and generalized linear objectives.
/// </summary>
public static class LbfgsSolver
{
    public delegate double ObjectiveAndGradientFn(ReadOnlySpan<double> parameters, Span<double> gradientOut);

    public static (int iterations, bool converged, double finalLoss) Minimize(
        Span<double> parameters,
        ObjectiveAndGradientFn evaluate,
        int maxIterations = 300,
        double tolerance = 1e-6,
        int historySize = 10)
    {
        if (maxIterations <= 0) throw new ArgumentOutOfRangeException(nameof(maxIterations));
        if (tolerance <= 0.0 || !double.IsFinite(tolerance)) throw new ArgumentOutOfRangeException(nameof(tolerance));
        if (historySize <= 0) throw new ArgumentOutOfRangeException(nameof(historySize));

        int dim = parameters.Length;
        double[] grad = new double[dim];
        double[] nextX = new double[dim];
        double[] nextGrad = new double[dim];
        double[] dir = new double[dim];

        double loss = evaluate(parameters, grad);
        if (MaxAbs(grad) <= tolerance)
        {
            return (0, true, loss);
        }

        var sHist = new double[historySize][];
        var yHist = new double[historySize][];
        var rhoHist = new double[historySize];
        double[] q = new double[dim];
        double[] alpha = new double[historySize];
        int histCount = 0;
        int histHead = 0;
        double hDiag = 1.0;

        int iters = 0;
        bool converged = false;

        for (int iter = 0; iter < maxIterations; iter++)
        {
            iters = iter + 1;

            grad.CopyTo(q, 0);
            for (int k = 0; k < histCount; k++)
            {
                int slot = (histHead - 1 - k + historySize) % historySize;
                alpha[k] = rhoHist[slot] * Dot(sHist[slot], q);
                AddScaled(q, yHist[slot], -alpha[k]);
            }

            for (int j = 0; j < dim; j++) dir[j] = hDiag * q[j];

            for (int k = histCount - 1; k >= 0; k--)
            {
                int slot = (histHead - 1 - k + historySize) % historySize;
                double beta = rhoHist[slot] * Dot(yHist[slot], dir);
                AddScaled(dir, sHist[slot], alpha[k] - beta);
            }

            for (int j = 0; j < dim; j++) dir[j] = -dir[j];

            double dirDeriv = Dot(grad, dir);
            if (dirDeriv >= 0.0 || !double.IsFinite(dirDeriv))
            {
                for (int j = 0; j < dim; j++) dir[j] = -grad[j];
                histCount = 0;
                hDiag = 1.0;
                dirDeriv = Dot(grad, dir);
                if (dirDeriv >= 0.0) break;
            }

            double step = 1.0;
            bool accepted = false;
            double nextLoss = loss;
            for (int ls = 0; ls < 32; ls++)
            {
                for (int j = 0; j < dim; j++) nextX[j] = parameters[j] + step * dir[j];
                nextLoss = evaluate(nextX, nextGrad);
                if (double.IsFinite(nextLoss) && nextLoss <= loss + 1e-4 * step * dirDeriv)
                {
                    accepted = true;
                    break;
                }
                step *= 0.5;
            }

            if (!accepted) break;

            double[] sVec = new double[dim];
            double[] yVec = new double[dim];
            double sy = 0.0, yy = 0.0, maxMove = 0.0;
            for (int j = 0; j < dim; j++)
            {
                double sj = nextX[j] - parameters[j];
                double yj = nextGrad[j] - grad[j];
                sVec[j] = sj;
                yVec[j] = yj;
                sy += sj * yj;
                yy += yj * yj;
                double absM = Math.Abs(sj);
                if (absM > maxMove) maxMove = absM;
            }

            nextX.CopyTo(parameters);
            Array.Copy(nextGrad, grad, dim);
            double relDrop = Math.Abs(loss - nextLoss) / Math.Max(1.0, Math.Abs(loss));
            loss = nextLoss;

            if (MaxAbs(grad) <= tolerance || (maxMove < 1e-12 && relDrop < 1e-12))
            {
                converged = true;
                break;
            }

            if (sy > 1e-12 * Math.Sqrt(Dot(sVec, sVec) * yy) && yy > 1e-24)
            {
                sHist[histHead] = sVec;
                yHist[histHead] = yVec;
                rhoHist[histHead] = 1.0 / sy;
                hDiag = sy / yy;
                histHead = (histHead + 1) % historySize;
                if (histCount < historySize) histCount++;
            }
        }

        return (iters, converged, loss);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double Dot(ReadOnlySpan<double> a, ReadOnlySpan<double> b)
    {
        double sum = 0.0;
        for (int i = 0; i < a.Length; i++) sum += a[i] * b[i];
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddScaled(double[] target, ReadOnlySpan<double> addend, double scale)
    {
        for (int i = 0; i < target.Length; i++) target[i] += scale * addend[i];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double MaxAbs(ReadOnlySpan<double> v)
    {
        double best = 0.0;
        for (int i = 0; i < v.Length; i++)
        {
            double a = Math.Abs(v[i]);
            if (a > best) best = a;
        }
        return best;
    }
}
