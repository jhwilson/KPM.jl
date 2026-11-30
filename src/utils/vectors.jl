using Statistics, LinearAlgebra

"""
Normalize (in place) a collection of vectors in an (NH, NR) array `psi_in`,
where each column `psi_in[:, NRi]` is a separate vector.

`centering=true` subtracts each column's mean first. Note this makes every
vector exactly orthogonal to the uniform state, which biases the stochastic
trace estimator by a rank-one projection (the uniform component of the
spectrum is silently removed) — an O(1/D) effect in general, but exact and
arbitrarily large for operators with weight on the uniform state. The
default is therefore `centering=false`, which keeps E[ψψ†] ∝ I.
"""
function normalize_by_col(psi_in, NR; centering = false)
    for NRi = 1:NR
        psi_in_NRi = @view psi_in[:, NRi]
        psi_in_NRi .-= (mean(psi_in_NRi) * centering)
        psi_in_NRi ./= norm(psi_in_NRi)
    end
end

"""
orthonormalize the column vectors of `A`. In-place.

Using classical Gram-Schmit.

When orthogonality is extremely important, applying the same
method twice may help, according to
[this note](http://stoppels.blog/posts/orthogonalization-performance).
"""
function gram_schmidt!(A)
    i_max = size(A, 2)
    Aviews = map(i -> view(A, :, i), 1:i_max)
    Aviews[1] ./= norm(Aviews[1])
    for (i, Aview) in enumerate(Aviews[2:end])
        prev_space = @view A[:, 1:i]
        tmp = (prev_space' * Aview)
        # allocates N for number of columns.

        mul!(Aview, prev_space, tmp, -1, 1)
        Aview ./= norm(Aview)
    end
end

"""
orthonormalize the column vectors of `A`. See `gram_schmidt!`, the in-place
version for details.
"""
function gram_schmidt(A)
    A = copy(A)
    gram_schmidt!(A)
    return A
end

# Moment reductions stay on the recurrence device. On the CPU `target` is the
# caller's host matrix; the CUDA extension supplies a device accumulator and
# copies it back once after the recurrence.
moment_accumulator(::Union{Array,SubArray}, target::Union{Array,SubArray}) = target

function columnwise_dot!(
    target::Union{Array,SubArray},
    n::Int,
    A::Union{Array,SubArray},
    B::Union{Array,SubArray};
    alpha::Number = 1,
    beta_col::Int = 0,
    beta_scale::Number = 0,
)
    for i in axes(A, 2)
        beta = beta_col == 0 ? zero(eltype(target)) : beta_scale * target[i, beta_col]
        target[i, n] = alpha * dot(view(A, :, i), view(B, :, i)) + beta
    end
    return nothing
end

copy_moment_accumulator!(
    target::Union{Array,SubArray},
    source::Union{Array,SubArray},
) = (copyto!(target, source); nothing)

# Ring-buffer index helpers: 3-slot ring ...
r_i(n) = mod(n - 1, 3) + 1
r_ip(n) = mod(n - 2, 3) + 1
r_ipp(n) = mod(n - 3, 3) + 1

# ... and 2-slot ring, where slot ipp is always overwritten by slot i.
r2_i(n) = mod(n - 1, 2) + 1
r2_ip(n) = mod(n - 2, 2) + 1
r2_ipp(n) = mod(n - 1, 2) + 1
