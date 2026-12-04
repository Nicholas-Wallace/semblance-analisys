############################################
### pipeline for db_scan in a velan plot ###
############################################

# Lendo o arquivo .su (saída do suvelan)
data = read_su("data/vel_1000_mute.su")
matrix = create_matrix(data)
# aplicando os filtros de threashold e de tempo
P = threshold_semblance(matrix, percentile=98, min_row=98, max_row=380)


# aplicando cluterização na matriz do semblance
db = dbscan_semblance(P, 0.2, min_neighbors=5, min_cluster_size=2, normalize=true)
db_w0 = dbscan_semblance(P, 0.2, min_neighbors=5, min_cluster_size=2, value_weight=0,normalize=true)
db_nn = dbscan_semblance(P, 10, min_neighbors=5, min_cluster_size=5, normalize=false)

# coordenadas ajudstadas

n_time, n_trace = size(matrix)
time_s = (0:n_time-1) .* 0.02

x_start = 1400
x_step = 25
trace_x = x_start .+ (0:n_trace-1) .* x_step

# plotando o semblance
plot = heatmap(
           trace_x, time_s, matrix;
           title="Clusters Resultantes",
           xlabel="Velocity (m/s)",
           ylabel="Time (s)",
           color=:viridis,
           yflip=true,
           size=(600, 800)
       )

# plotando os clusters separados por cores
for (i, cluster) in enumerate(db.result.clusters)
           idx = vcat(cluster.core_indices, cluster.boundary_indices)
    
           px = trace_x[db.points.x[idx]]
           pt = time_s[db.points.y[idx]]

           scatter!(plot,
                    px,
                    pt;
                    label=false,
                    markersize=2,
                    markerstrokewidth=0)
end

savefig("presentation/figures/clusters.png")


plot = plot = heatmap(
           trace_x, time_s, matrix;
           xlabel="Velocity (m/s)",
           ylabel="Time (s)",
           color=:viridis,
           yflip=true,
           size=(600, 800)
       )

# o ponto a ser picado é o ponto de maior semblance no cluster
# a função get_velocity_pick faz exatamente isso
db_picks = get_velocity_picks(db)
db_w0_picks = get_velocity_picks(db_w0)
db_nn_picks = get_velocity_picks(db_nn)

results = (
    ("db", db, db_picks),
    ("db_w0", db_w0, db_w0_picks),
    ("db_nn", db_nn, db_nn_picks),
)

# salvando os plots com os picks em cada teste
for (name, result, picks) in results
    p = heatmap(
        trace_x, time_s, matrix;
        title="Picked velocities - $name",
        xlabel="Velocity (m/s)",
        ylabel="Time (s)",
        color=:viridis,
        yflip=true,
        size=(600, 800)
    )

    if !isempty(picks)
        px = trace_x[[pick.trace for pick in picks]]
        pt = time_s[[pick.time for pick in picks]]

        scatter!(p, px, pt;
                 marker=:star4,
                 markersize=10,
                 markerstrokecolor=:white,
                 markerstrokewidth=1,
                 color=:red,
                 label="Max semblance point")
    end

    savefig(p, "presentation/figures/velocity_picks_$(name).png")
end

# k means comparation
p_kmeans10= heatmap(
        trace_x, time_s, matrix;
        title="Picked velocities - K MEANS",
        xlabel="Velocity (m/s)",
        ylabel="Time (s)",
        color=:viridis,
        yflip=true,
        size=(600, 800)
       )

km10 = kmeans_semblance(
    P, 10;
    normalize=true,
    use_value=true,
    seed=1
)

cx = first(trace_x) .+
     (km10.centers_original[1, :] .- 1) .* (trace_x[2] - trace_x[1])

ct = first(time_s) .+
     (km10.centers_original[2, :] .- 1) .* (time_s[2] - time_s[1])

scatter!(p_kmeans10, cx, ct;
         marker=:star4,
         markersize=10,
         color=:red,
         markerstrokecolor=:white,
         markerstrokewidth=1,
         label="K-means centroids")

savefig(p_kmeans10, "presentation/figures/kmeans_k10.png")
