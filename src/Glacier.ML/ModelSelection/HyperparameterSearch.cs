using System;
using System.Collections.Generic;
using System.Threading.Tasks;

namespace Glacier.ML.ModelSelection;

public abstract record HpoParamSpec(string Name);
public sealed record FloatParamSpec(string Name, double Min, double Max, bool LogScale = false) : HpoParamSpec(Name);
public sealed record IntParamSpec(string Name, int Min, int Max) : HpoParamSpec(Name);
public sealed record ChoiceParamSpec(string Name, string[] Choices) : HpoParamSpec(Name);

public sealed class ParameterSpace
{
    private readonly List<HpoParamSpec> _specs = new();
    public IReadOnlyList<HpoParamSpec> Specs => _specs;

    public ParameterSpace AddFloat(string name, double min, double max, bool logScale = false)
    {
        _specs.Add(new FloatParamSpec(name, min, max, logScale));
        return this;
    }

    public ParameterSpace AddInt(string name, int min, int max)
    {
        _specs.Add(new IntParamSpec(name, min, max));
        return this;
    }

    public ParameterSpace AddChoice(string name, params string[] choices)
    {
        _specs.Add(new ChoiceParamSpec(name, choices));
        return this;
    }
}

public sealed class TrialParams
{
    private readonly Dictionary<string, double> _numeric = new(StringComparer.Ordinal);
    private readonly Dictionary<string, string> _choices = new(StringComparer.Ordinal);

    internal void SetNumeric(string key, double value) => _numeric[key] = value;
    internal void SetChoice(string key, string value) => _choices[key] = value;

    public double GetFloat(string name) => _numeric[name];
    public int GetInt(string name) => (int)Math.Round(_numeric[name]);
    public string GetChoice(string name) => _choices[name];
}

public sealed record HpoResult(TrialParams BestParams, double BestScore, int EvaluatedTrials);

/// <summary>
/// Multi-fidelity Hyperparameter Optimization: Successive Halving (<see cref="HalvingSearchCV"/> / ASHA)
/// and Bayesian Tree-structured Parzen Estimator (<see cref="BayesianTpeSearch"/>).
/// </summary>
public static class HyperparameterSearch
{
    public static HpoResult HalvingSearchCV(
        ParameterSpace space,
        Func<TrialParams, int, double> evaluateWithResource,
        int numInitialCandidates = 18,
        int minResource = 1,
        int maxResource = 9,
        int factor = 3,
        bool maximize = true,
        int seed = 42,
        bool parallel = true)
    {
        ArgumentNullException.ThrowIfNull(space);
        ArgumentNullException.ThrowIfNull(evaluateWithResource);
        if (numInitialCandidates <= 0 || minResource <= 0 || maxResource < minResource || factor < 2)
            throw new ArgumentOutOfRangeException(nameof(numInitialCandidates));

        var rng = new Random(seed);
        var candidates = new List<TrialParams>(numInitialCandidates);
        for (int i = 0; i < numInitialCandidates; i++) candidates.Add(SampleRandom(space, rng));

        TrialParams bestParams = candidates[0];
        double bestScore = maximize ? double.NegativeInfinity : double.PositiveInfinity;
        int totalEvals = 0;

        int resource = minResource;
        while (candidates.Count > 0)
        {
            double[] scores = new double[candidates.Count];
            if (parallel && candidates.Count > 1)
            {
                Parallel.For(0, candidates.Count, i => scores[i] = evaluateWithResource(candidates[i], resource));
            }
            else
            {
                for (int i = 0; i < candidates.Count; i++) scores[i] = evaluateWithResource(candidates[i], resource);
            }
            totalEvals += candidates.Count;

            int[] order = new int[candidates.Count];
            for (int i = 0; i < order.Length; i++) order[i] = i;
            Array.Sort(order, (a, b) => maximize ? scores[b].CompareTo(scores[a]) : scores[a].CompareTo(scores[b]));

            if ((maximize && scores[order[0]] > bestScore) || (!maximize && scores[order[0]] < bestScore))
            {
                bestScore = scores[order[0]];
                bestParams = candidates[order[0]];
            }

            if (resource >= maxResource || candidates.Count == 1) break;

            int nextResource = Math.Min(maxResource, resource * factor);
            int keep = Math.Max(1, candidates.Count / factor);
            var survivors = new List<TrialParams>(keep);
            for (int i = 0; i < keep; i++) survivors.Add(candidates[order[i]]);
            candidates = survivors;
            resource = nextResource;
        }

        return new HpoResult(bestParams, bestScore, totalEvals);
    }

    public static HpoResult BayesianTpeSearch(
        ParameterSpace space,
        Func<TrialParams, double> evaluate,
        int nTrials = 30,
        int nStartupTrials = 8,
        double gamma = 0.25,
        bool maximize = true,
        int seed = 42)
    {
        ArgumentNullException.ThrowIfNull(space);
        ArgumentNullException.ThrowIfNull(evaluate);
        if (nTrials <= 0) throw new ArgumentOutOfRangeException(nameof(nTrials));

        var rng = new Random(seed);
        var history = new List<(TrialParams p, double score)>(nTrials);
        TrialParams bestParams = SampleRandom(space, rng);
        double bestScore = maximize ? double.NegativeInfinity : double.PositiveInfinity;

        for (int t = 0; t < nTrials; t++)
        {
            TrialParams cand = t < nStartupTrials
                ? SampleRandom(space, rng)
                : SampleTpe(space, history, gamma, maximize, rng);

            double score = evaluate(cand);
            history.Add((cand, score));

            if ((maximize && score > bestScore) || (!maximize && score < bestScore))
            {
                bestScore = score;
                bestParams = cand;
            }
        }

        return new HpoResult(bestParams, bestScore, nTrials);
    }

    private static TrialParams SampleRandom(ParameterSpace space, Random rng)
    {
        var p = new TrialParams();
        foreach (var spec in space.Specs)
        {
            switch (spec)
            {
                case FloatParamSpec fs:
                    double u = rng.NextDouble();
                    double val = fs.LogScale
                        ? Math.Exp(Math.Log(fs.Min) + u * (Math.Log(fs.Max) - Math.Log(fs.Min)))
                        : fs.Min + u * (fs.Max - fs.Min);
                    p.SetNumeric(fs.Name, val);
                    break;
                case IntParamSpec ispec:
                    p.SetNumeric(ispec.Name, rng.Next(ispec.Min, ispec.Max + 1));
                    break;
                case ChoiceParamSpec cs:
                    p.SetChoice(cs.Name, cs.Choices[rng.Next(cs.Choices.Length)]);
                    break;
            }
        }
        return p;
    }

    private static TrialParams SampleTpe(
        ParameterSpace space,
        List<(TrialParams p, double score)> history,
        double gamma,
        bool maximize,
        Random rng)
    {
        var sorted = new List<(TrialParams p, double score)>(history);
        sorted.Sort((a, b) => maximize ? b.score.CompareTo(a.score) : a.score.CompareTo(b.score));

        int nGood = Math.Clamp((int)Math.Ceiling(sorted.Count * gamma), 1, sorted.Count - 1);
        var good = sorted.GetRange(0, nGood);
        var bad = sorted.GetRange(nGood, sorted.Count - nGood);

        const int eiCandidates = 24;
        TrialParams bestCand = SampleRandom(space, rng);
        double bestEi = double.NegativeInfinity;

        for (int c = 0; c < eiCandidates; c++)
        {
            var cand = new TrialParams();
            double logRatio = 0.0;

            foreach (var spec in space.Specs)
            {
                switch (spec)
                {
                    case FloatParamSpec fs:
                    {
                        double minV = fs.LogScale ? Math.Log(fs.Min) : fs.Min;
                        double maxV = fs.LogScale ? Math.Log(fs.Max) : fs.Max;
                        double span = Math.Max(1e-9, maxV - minV);
                        double sigma = span / Math.Max(2.0, Math.Sqrt(nGood));

                        // Sample from 1D KDE over good observations
                        var anchor = good[rng.Next(good.Count)].p;
                        double mu = fs.LogScale ? Math.Log(anchor.GetFloat(fs.Name)) : anchor.GetFloat(fs.Name);
                        double z = Math.Clamp(mu + SampleStandardNormal(rng) * sigma, minV, maxV);
                        double rawVal = fs.LogScale ? Math.Exp(z) : z;
                        cand.SetNumeric(fs.Name, rawVal);

                        double l = KdeDensity(z, good, fs, sigma);
                        double g = KdeDensity(z, bad, fs, sigma);
                        logRatio += Math.Log(Math.Max(l, 1e-12)) - Math.Log(Math.Max(g, 1e-12));
                        break;
                    }
                    case IntParamSpec ispec:
                    {
                        double sigma = Math.Max(1.0, (ispec.Max - ispec.Min) / Math.Max(2.0, Math.Sqrt(nGood)));
                        double mu = good[rng.Next(good.Count)].p.GetInt(ispec.Name);
                        int val = Math.Clamp((int)Math.Round(mu + SampleStandardNormal(rng) * sigma), ispec.Min, ispec.Max);
                        cand.SetNumeric(ispec.Name, val);

                        double l = KdeDensityInt(val, good, ispec, sigma);
                        double g = KdeDensityInt(val, bad, ispec, sigma);
                        logRatio += Math.Log(Math.Max(l, 1e-12)) - Math.Log(Math.Max(g, 1e-12));
                        break;
                    }
                    case ChoiceParamSpec cs:
                    {
                        string chosen = rng.NextDouble() < 0.8
                            ? good[rng.Next(good.Count)].p.GetChoice(cs.Name)
                            : cs.Choices[rng.Next(cs.Choices.Length)];
                        cand.SetChoice(cs.Name, chosen);
                        break;
                    }
                }
            }

            if (logRatio > bestEi)
            {
                bestEi = logRatio;
                bestCand = cand;
            }
        }

        return bestCand;
    }

    private static double KdeDensity(double x, List<(TrialParams p, double score)> group, FloatParamSpec fs, double sigma)
    {
        double sum = 0.0;
        double invVar = 1.0 / (2.0 * sigma * sigma);
        for (int i = 0; i < group.Count; i++)
        {
            double v = fs.LogScale ? Math.Log(group[i].p.GetFloat(fs.Name)) : group[i].p.GetFloat(fs.Name);
            double d = x - v;
            sum += Math.Exp(-d * d * invVar);
        }
        return sum / group.Count;
    }

    private static double KdeDensityInt(int x, List<(TrialParams p, double score)> group, IntParamSpec ispec, double sigma)
    {
        double sum = 0.0;
        double invVar = 1.0 / (2.0 * sigma * sigma);
        for (int i = 0; i < group.Count; i++)
        {
            double d = x - group[i].p.GetInt(ispec.Name);
            sum += Math.Exp(-d * d * invVar);
        }
        return sum / group.Count;
    }

    private static double SampleStandardNormal(Random rng)
    {
        double u1 = Math.Max(1e-12, rng.NextDouble());
        double u2 = rng.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
    }
}
