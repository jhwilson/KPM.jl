using KPM:
    hn, JacksonKernel, LorentzKernels, muND_apply_kernel_and_h, mu2D_apply_kernel_and_h

# test hn work as expected
@test hn(0) == 1
@test hn(1) == hn(2) == hn(3) == 2

NC=15
mu_1d = ones(NC)
mu_2d = ones(NC, NC)
mu_3d = ones(NC, NC, NC)

for kernel in [
    KPM.JacksonKernel,
    KPM.LorentzKernels(1.0),
    KPM.LorentzKernels(2.0),
    # add here when any new kernel is implemented
]

    # Kernel-dressed moments live on the active device by contract; bring
    # them to the host before the scalar-indexing assertions below.
    mu_1d_tilde =
        KPM.maybe_to_host(KPM.muND_apply_kernel_and_h(mu_1d, NC, kernel; dims = [1]))
    @test all(imag(mu_1d_tilde) .≈ 0) # stays real
    mu_1d_tilde = real(mu_1d_tilde)
    @test mu_1d_tilde[1] == 1 < mu_1d_tilde[2] # first term should be 1, and second term (after applying hn) should be larger than first 
    @test mu_1d_tilde[NC] < (2/NC) # all kernel should have very small last term, not larger than 1/NC *usually*
    @test all(mu_1d_tilde[2:(end-1)] .> mu_1d_tilde[3:end]) # kernel should be damping by NC.
end

mu_3d_tilde = KPM.maybe_to_host(
    KPM.muND_apply_kernel_and_h(mu_3d, NC, KPM.JacksonKernel; dims = [1, 2, 3]),
)
@test all(imag(mu_3d_tilde) .≈ 0) # stays real
mu_3d_tilde = real(mu_3d_tilde)
@test all(mu_3d_tilde[1, :, :] .== mu_3d_tilde[:, 1, :] .== mu_3d_tilde[:, :, 1]) # should be symmetric
@test all(
    mu_3d_tilde[1, :, :]/mu_3d_tilde[1, 1, 1] .≈
    mu_3d_tilde[2, :, :]/mu_3d_tilde[2, 1, 1],
)

# integer λ is accepted and equals the Float64 kernel; non-positive or
# non-finite λ is rejected
@test KPM.LorentzKernels(4).(0:(NC-1), NC) == KPM.LorentzKernels(4.0).(0:(NC-1), NC)
@test_throws ArgumentError KPM.LorentzKernels(0)
@test_throws ArgumentError KPM.LorentzKernels(Inf)

# the documented Jackson formula, including g_0 = 1 and zero beyond the cutoff
jackson_formula(n, N) =
    ((N + 1 - n) * cos(pi * n / (N + 1)) + sin(pi * n / (N + 1)) * cot(pi / (N + 1))) /
    (N + 1)
@test JacksonKernel(0, NC) ≈ 1 rtol = 1e-14
@test JacksonKernel.(0:(NC-1), NC) ≈ jackson_formula.(0:(NC-1), NC) rtol = 1e-14
@test JacksonKernel(NC, NC) == 0
