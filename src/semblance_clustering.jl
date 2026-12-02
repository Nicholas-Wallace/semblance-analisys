using Clustering
using Statistics
using Random

"""
    SemblancePoints{T}

Thresholded pixels from a semblance matrix.

`x` is the trace/column index, `y` is the time/row index, and `value` is the
semblance value at each selected pixel. `mask` has the same size as the input
matrix, so it can be used directly with `heatmap`.

Plot with:

```julia
using Plots
p = threshold_semblance(S; percentile=95)
scatter(p.x, p.y; marker_z=p.value, markersize=2)
heatmap(p.mask)
```
"""
struct SemblancePoints{T<:AbstractFloat}
    x::Vector{Int}
    y::Vector{Int}
    value::Vector{T}
    idx::Vector{CartesianIndex{2}}
    threshold::T
    mask::BitMatrix
end

Base.length(points::SemblancePoints) = length(points.x)

"""
    SemblanceClusters

Output of [`kmeans_semblance`](@ref).

`points` contains the thresholded pixels (`x`, `y`, `value`), `assignments` is
the cluster label for each point, and `labels` is a matrix the same size as the
semblance matrix where `0` means "below threshold".

Plot with:

```julia
using Plots
clusters = kmeans_semblance(S, 5; percentile=95)
scatter(clusters.points.x, clusters.points.y;
        group=clusters.assignments, marker_z=clusters.points.value,
        markersize=2)
heatmap(clusters.labels)
```
"""
struct SemblanceClusters{T<:AbstractFloat,C<:AbstractMatrix{<:AbstractFloat},R<:KmeansResult}
    points::SemblancePoints{T}
    assignments::Vector{Int}
    centers::C
    centers_original::C
    labels::Matrix{Int}
    result::R
end

Base.length(clusters::SemblanceClusters) = length(clusters.assignments)

"""
    SemblanceDbscan

Output of [`dbscan_semblance`](@ref).

`assignments` is the DBSCAN cluster for each thresholded point (`0` means
noise). `labels` has the same size as the semblance matrix: `0` is below
threshold, `-1` is noise, and positive values are cluster labels.
`centroids_original` contains the mean `(trace, time, value)` of each cluster
and is ready to overlay on a heatmap.
"""
struct SemblanceDbscan{T<:AbstractFloat}
    points::SemblancePoints{T}
    assignments::Vector{Int}
    labels::Matrix{Int}
    centroids_original::Matrix{T}
    is_core::BitVector
    is_boundary::BitVector
    is_noise::BitVector
    result::DbscanResult
end

Base.length(clusters::SemblanceDbscan) = length(clusters.assignments)

"""
    threshold_semblance(S; percentile=95, max_points=nothing, use_abs=false,
                        min_row=1, max_row=nothing)

Select pixels of `S` whose value is at or above a percentile threshold.

Only rows `min_row:max_row` are considered before computing the threshold, so
`min_row` and `max_row` can be used to ignore early and late samples. By
default `max_row` is the last row of `S`. The result is a
[`SemblancePoints`](@ref) with plot-ready vectors `x`, `y`, and `value`. If
`max_points` is set, only the strongest `max_points` pixels are kept.
"""
function threshold_semblance(S::AbstractMatrix{<:Real};
                             percentile::Real=95.0,
                             max_points::Union{Nothing,Integer}=nothing,
                             use_abs::Bool=false,
                             min_row::Integer=1,
                             max_row::Union{Nothing,Integer}=nothing)
    0 <= percentile <= 100 ||
        throw(ArgumentError("percentile must be in [0, 100], got $percentile"))
    size(S, 1) > 0 && size(S, 2) > 0 ||
        throw(ArgumentError("S must be a non-empty matrix"))
    max_points === nothing || max_points > 0 ||
        throw(ArgumentError("max_points must be positive"))

    last_row = max_row === nothing ? size(S, 1) : max_row
    1 <= min_row <= last_row <= size(S, 1) ||
        throw(ArgumentError("expected 1 <= min_row <= max_row <= $(size(S, 1)), got min_row=$min_row, max_row=$last_row"))

    vals = use_abs ? abs.(S) : S
    finite = isfinite.(vals)
    if min_row > 1
        finite[1:min_row-1, :] .= false
    end
    if last_row < size(S, 1)
        finite[last_row+1:end, :] .= false
    end
    any(finite) ||
        throw(ArgumentError("S contains no finite values in rows $min_row:$last_row"))

    threshold = quantile(vals[finite], percentile / 100)
    mask = finite .& (vals .>= threshold)
    idx = findall(mask)

    if max_points !== nothing && length(idx) > max_points
        order = partialsortperm(idx, 1:max_points; by=i -> vals[i], rev=true)
        idx = idx[order]
        threshold = minimum(vals[i] for i in idx)
        mask = falses(size(S))
        mask[idx] .= true
    end

    x = getindex.(idx, 2)
    y = getindex.(idx, 1)
    value = float.(vals[idx])
    T = eltype(value)

    return SemblancePoints{T}(x, y, value, idx, convert(T, threshold), mask)
end

"""
    pixel_features(points; normalize=true, use_value=true, value_weight=1.0)

Build the `d × n` feature matrix expected by `Clustering.kmeans`, where each
column is one pixel. Rows are trace index, time index, and optionally the
semblance value. Features are z-scored before `value_weight` is applied.
"""
function pixel_features(points::SemblancePoints;
                        normalize::Bool=true,
                        use_value::Bool=true,
                        value_weight::Real=1.0)
    n = length(points)
    n > 0 || throw(ArgumentError("points is empty"))

    d = use_value ? 3 : 2
    X = Matrix{Float32}(undef, d, n)
    @views X[1, :] .= points.x
    @views X[2, :] .= points.y
    if use_value
        @views X[3, :] .= points.value
    end

    means = zeros(Float32, d)
    stds = ones(Float32, d)
    if normalize
        for i in 1:d
            m = mean(@view X[i, :])
            s = std(@view X[i, :])
            means[i] = m
            stds[i] = s > 0 ? s : 1.0f0
            @views X[i, :] .= (X[i, :] .- m) ./ stds[i]
        end
    end

    if use_value
        @views X[3, :] .*= Float32(value_weight)
    end

    return (X=X, means=means, stds=stds, use_value=use_value,
            value_weight=Float32(value_weight), normalize=normalize)
end

function _inverse_transform_centers(centers::AbstractMatrix{<:AbstractFloat}, features)
    C = similar(centers)
    d = size(centers, 1)
    for j in axes(centers, 2)
        for i in 1:d
            C[i, j] = centers[i, j] * features.stds[i] + features.means[i]
        end
        if features.use_value
            if features.value_weight != 0
                C[3, j] /= features.value_weight
            else
                C[3, j] = NaN
            end
        end
    end
    return C
end

"""
    kmeans_semblance(points::SemblancePoints, k; kwargs...)
    kmeans_semblance(S::AbstractMatrix, k; percentile=95, max_points=nothing,
                     use_abs=false, min_row=1, max_row=nothing, kwargs...)

Run K-means on thresholded semblance pixels.

`kmeans_semblance(S, k; ...)` thresholds `S` first and returns a
[`SemblanceClusters`](@ref); `min_row`, `max_row`, and the other threshold
options are passed to [`threshold_semblance`](@ref). Use
`kmeans_semblance(points, k; ...)` if you already have thresholded points.
"""
function kmeans_semblance(points::SemblancePoints, k::Integer;
                          normalize::Bool=true,
                          use_value::Bool=true,
                          value_weight::Real=1.0,
                          seed::Integer=1,
                          maxiter::Integer=200,
                          tol::Real=1e-6,
                          init=:kmpp,
                          display::Symbol=:none)
    n = length(points)
    n > 0 || throw(ArgumentError("no points above the threshold"))
    1 <= k <= n || throw(ArgumentError("k must be in 1:$n, got $k"))

    features = pixel_features(points; normalize=normalize,
                              use_value=use_value, value_weight=value_weight)
    result = kmeans(features.X, k;
                    init=init,
                    maxiter=maxiter,
                    tol=tol,
                    display=display,
                    rng=MersenneTwister(seed))

    labels = zeros(Int, size(points.mask))
    labels[points.idx] .= result.assignments
    centers_original = _inverse_transform_centers(result.centers, features)

    return SemblanceClusters(points, result.assignments, result.centers,
                             centers_original, labels, result)
end

function kmeans_semblance(S::AbstractMatrix{<:Real}, k::Integer;
                          percentile::Real=95.0,
                          max_points::Union{Nothing,Integer}=nothing,
                          use_abs::Bool=false,
                          min_row::Integer=1,
                          max_row::Union{Nothing,Integer}=nothing,
                          kwargs...)
    points = threshold_semblance(S; percentile=percentile,
                                 max_points=max_points, use_abs=use_abs,
                                 min_row=min_row, max_row=max_row)
    return kmeans_semblance(points, k; kwargs...)
end

"""
    dbscan_semblance(points::SemblancePoints, radius; kwargs...)
    dbscan_semblance(S::AbstractMatrix, radius; percentile=95, max_points=nothing,
                     use_abs=false, min_row=1, max_row=nothing, kwargs...)

Run DBSCAN on thresholded semblance pixels.

`radius` is the neighborhood radius in the selected feature space. Because
`pixel_features` z-scores features by default, `radius` is in standardized
units when `normalize=true`; use `normalize=false` for raw trace/time/value
units. `min_neighbors` and `min_cluster_size` control the density requirement,
and `leafsize` is passed to the KDTree.

With `use_value=true`, the semblance value is included as a third feature. If
the thresholded points have nearly constant values, z-scoring can amplify small
value noise; use `use_value=false` or `value_weight=0` for spatial-only
clusters.

DBSCAN labels thresholded points as `0` when they are noise. In the returned
[`SemblanceDbscan`](@ref), `assignments` follows that convention, while
`labels` uses `-1` for noise so it is distinguishable from below-threshold
pixels (`0`).

Plot with:

```julia
using Plots
d = dbscan_semblance(S, 0.35; percentile=95, min_neighbors=5, min_cluster_size=20)
p = heatmap(S; color=:grays, yflip=true)
keep = d.assignments .> 0
scatter!(p, d.points.x[keep], d.points.y[keep];
         group=d.assignments[keep], markersize=2)
scatter!(p, d.points.x[d.is_noise], d.points.y[d.is_noise];
         marker=:x, color=:gray, label="noise")
scatter!(p, d.centroids_original[1, :], d.centroids_original[2, :];
         marker=:cross, markersize=10, color=:red, label="centroids")
```
"""
function dbscan_semblance(points::SemblancePoints, radius::Real;
                          normalize::Bool=true,
                          use_value::Bool=true,
                          value_weight::Real=1.0,
                          min_neighbors::Integer=5,
                          min_cluster_size::Integer=5,
                          leafsize::Integer=20)
    n = length(points)
    n > 0 || throw(ArgumentError("no points above the threshold"))
    radius >= 0 || throw(ArgumentError("radius must be nonnegative, got $radius"))
    min_neighbors >= 1 ||
        throw(ArgumentError("min_neighbors must be at least 1, got $min_neighbors"))
    min_cluster_size >= 1 ||
        throw(ArgumentError("min_cluster_size must be at least 1, got $min_cluster_size"))
    leafsize >= 1 ||
        throw(ArgumentError("leafsize must be at least 1, got $leafsize"))

    features = pixel_features(points; normalize=normalize,
                              use_value=use_value, value_weight=value_weight)
    result = dbscan(features.X, radius;
                    min_neighbors=min_neighbors,
                    min_cluster_size=min_cluster_size,
                    leafsize=leafsize)

    labels = zeros(Int, size(points.mask))
    labels[points.idx] .= ifelse.(result.assignments .== 0, -1, result.assignments)

    is_noise = result.assignments .== 0
    is_core = falses(n)
    is_boundary = falses(n)
    for cluster in result.clusters
        is_core[cluster.core_indices] .= true
        is_boundary[cluster.boundary_indices] .= true
    end

    d = use_value ? 3 : 2
    centroids_original = Matrix{eltype(points.value)}(undef, d, length(result.clusters))
    for (j, cluster) in enumerate(result.clusters)
        members = vcat(cluster.core_indices, cluster.boundary_indices)
        centroids_original[1, j] = mean(@view points.x[members])
        centroids_original[2, j] = mean(@view points.y[members])
        if use_value
            centroids_original[3, j] = mean(@view points.value[members])
        end
    end

    return SemblanceDbscan(points, result.assignments, labels,
                           centroids_original, is_core, is_boundary,
                           is_noise, result)
end

function dbscan_semblance(S::AbstractMatrix{<:Real}, radius::Real;
                          percentile::Real=95.0,
                          max_points::Union{Nothing,Integer}=nothing,
                          use_abs::Bool=false,
                          min_row::Integer=1,
                          max_row::Union{Nothing,Integer}=nothing,
                          kwargs...)
    points = threshold_semblance(S; percentile=percentile,
                                 max_points=max_points, use_abs=use_abs,
                                 min_row=min_row, max_row=max_row)
    return dbscan_semblance(points, radius; kwargs...)
end

function get_velocity_picks(db)
  max_per_cluster = map(enumerate(db.result.clusters)) do (i, cluster)
    idx = vcat(cluster.core_indices, cluster.boundary_indices)

    value, k = findmax(@view db.points.value[idx])
    j = idx[k]

    ci = db.points.idx[j]

    (
     cluster = i,
     trace = db.points.x[j],
     time = db.points.y[j],
     row = ci[1],
     col = ci[2],
     value = value,
     point_index = j,
    )
  end
end
