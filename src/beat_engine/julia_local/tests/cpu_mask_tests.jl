# The serial pass lets us count exactly which DP0 rows the scatter reads.
struct CpuFluxProbe{T} <: AbstractMatrix{T}
    flux::Matrix{T}
    reads::Matrix{Int}
end
Base.size(p::CpuFluxProbe) = size(p.flux)
function Base.getindex(p::CpuFluxProbe, i::Int, j::Int)
    p.reads[i, j] += 1
    return p.flux[i, j]
end

@testset "Skip only exactly silent SIMD trial blocks" begin
    for T in (Float32, Float64), (symmetry, threaded) in ((:off, false), (:xy, true))
        mesh = _beat_cpu_simd_test_mesh(T, :xy)
        p, d = build_p1_space(mesh), build_dp0_space(mesh)
        # Keep subset positions, face numbers and flux rows distinct.
        dp0 = DP0Space(circshift(d.local_to_global, 79), d.global_dof_count)
        block = BeatEngineCore._BEAT_CPU_REGULAR_BLOCK_SIZE
        last = 2 * block + 19
        cache = build_beat_cpu_assembly_cache(mesh, p, dp0, triangle_rule(T, 4);
            element_indices=last:-1:1, symmetry_mode=symmetry, threaded)
        rows = dp0.local_to_global[cache.indices]
        function regular(flux)
            lhs = zeros(Complex{T}, p.global_dof_count, p.global_dof_count)
            rhs = zeros(Complex{T}, p.global_dof_count, size(flux, 2))
            BeatEngineCore._beat_cpu_bm_regular_simd_pass!(
                lhs, rhs, flux, mesh, cache.elements, cache.regular_quadrature, cache.indices,
                cache.color_groups, cache.threaded_enabled, cache.image_transforms, cache,
                T(17), Complex{T}(0, 1/17),
            )
            return lhs, rhs
        end

        for pos in (0, 1, block, block + 1, 2 * block, 2 * block + 1, last)
            q = zeros(Complex{T}, dp0.global_dof_count, 3)
            pos > 0 && (q[rows[pos], 3] = complex(T(1e-22), T(-1e-21)))
            # An extra drive forces every trial block to evaluate all RHS entries.
            ref_lhs, ref_rhs = regular(hcat(q, ones(Complex{T}, size(q, 1))))
            probe = CpuFluxProbe(q, zeros(Int, size(q)))
            lhs, rhs = regular(threaded ? q : probe)
            @test isequal(lhs, ref_lhs)
            @test isequal(rhs, ref_rhs[:, 1:3])
            @test iszero(rhs[:, 3]) == (pos == 0)
            if !threaded
                @test iszero(probe.reads[setdiff(axes(q, 1), rows), :])
                for first in 1:block:last
                    span = first:min(first + block - 1, last)
                    counts = probe.reads[rows[span], :]
                    @test pos in span ? all(>(1), counts) : all(==(1), counts)
                end
            end
        end
    end
end
