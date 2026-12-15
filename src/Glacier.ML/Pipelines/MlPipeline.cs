using System;
using System.Collections.Generic;
using Glacier.ML.Core;

namespace Glacier.ML.Pipelines;

/// <summary>
/// Native AOT-safe, zero-reflection machine learning pipeline composing typed <see cref="ITransformer"/> stages
/// followed by a final <see cref="IEstimator{TModel}"/> predictor.
/// </summary>
public sealed class MlPipeline<TModel> : IPredictor where TModel : class, IPredictor
{
    private readonly List<Action<FeatureMatrix>> _fitTransformers = new();
    private readonly List<ITransformer> _transformers = new();
    private readonly IEstimator<TModel> _estimator;
    private TModel? _fittedModel;

    public TModel FittedModel => _fittedModel ?? throw new InvalidOperationException("Pipeline has not been fit.");
    public IReadOnlyList<ITransformer> Transformers => _transformers;

    public MlPipeline(IEstimator<TModel> estimator)
    {
        _estimator = estimator ?? throw new ArgumentNullException(nameof(estimator));
    }

    public MlPipeline<TModel> AddStep<TTransformer>(TTransformer transformer)
        where TTransformer : class, ITransformer, IUnsupervisedEstimator<TTransformer>
    {
        ArgumentNullException.ThrowIfNull(transformer);
        _transformers.Add(transformer);
        _fitTransformers.Add(matrix =>
        {
            transformer.Fit(matrix);
            transformer.Transform(matrix);
        });
        return this;
    }

    /// <summary>
    /// Fits all preprocessing steps sequentially on a mutable working copy of <paramref name="features"/>
    /// (preserving caller's input matrix), then fits the final estimator.
    /// </summary>
    public TModel Fit(FeatureMatrix features, ReadOnlySpan<float> targets)
    {
        ArgumentNullException.ThrowIfNull(features);
        using FeatureMatrix work = CloneMutableRowMajor(features);
        for (int i = 0; i < _fitTransformers.Count; i++)
        {
            _fitTransformers[i](work);
        }
        _fittedModel = _estimator.Fit(work, targets);
        return _fittedModel;
    }

    public void Predict(FeatureMatrix features, Span<float> predictions)
    {
        ArgumentNullException.ThrowIfNull(features);
        var model = FittedModel;
        if (_transformers.Count == 0)
        {
            model.Predict(features, predictions);
            return;
        }

        using FeatureMatrix work = CloneMutableRowMajor(features);
        for (int i = 0; i < _transformers.Count; i++)
        {
            _transformers[i].Transform(work);
        }
        model.Predict(work, predictions);
    }

    public float PredictRow(ReadOnlySpan<float> row)
    {
        var model = FittedModel;
        if (_transformers.Count == 0) return model.PredictRow(row);

        int d = row.Length;
        Span<float> bufA = d <= 256 ? stackalloc float[d] : new float[d];
        Span<float> bufB = d <= 256 ? stackalloc float[d] : new float[d];
        row.CopyTo(bufA);

        for (int i = 0; i < _transformers.Count; i++)
        {
            _transformers[i].TransformRow(bufA, bufB);
            bufB.CopyTo(bufA);
        }
        return model.PredictRow(bufA);
    }

    private static FeatureMatrix CloneMutableRowMajor(FeatureMatrix src)
    {
        int rows = src.Rows;
        int cols = src.Columns;
        var dst = new FeatureMatrix(rows, cols, src.FeatureNames);
        for (int r = 0; r < rows; r++)
        {
            src.CopyRowTo(r, dst.GetRowSpan(r));
        }
        return dst;
    }
}
