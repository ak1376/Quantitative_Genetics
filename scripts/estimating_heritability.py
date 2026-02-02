import numpy as np 
import matplotlib.pyplot as plt
'''
This script will estimate heritability statistically. First it will compute the ratio of , and then use the regression of offspring on mid-parent values to estimate heritability.
'''

N_ind = 10_000
M_causal = 1_000
target_heritability = 0.7

# Traits in humans with high heritability (height, eye color) 
# Traits in humans with low heritability (depression)

allele_freqs = np.random.uniform(0.1, 0.5, M_causal)
genotypes_parents = np.random.binomial(2, allele_freqs, (N_ind, M_causal))
effect_sizes = np.random.normal(0, 1, M_causal)
env_effects = np.random.normal(0, 1, N_ind)

Z = genotypes_parents - 2 * allele_freqs  # broadcasts over rows
G = Z @ effect_sizes

V_A = np.var(G)
V_E = V_A * (1 - target_heritability) / target_heritability
E = np.random.normal(0, np.sqrt(V_E), N_ind)

pheno = G + E

print(f'Estimated heritability (V_A / V_P): {V_A / np.var(pheno)}')
print(f'Target heritability: {target_heritability}')

# ------------------------------
# Estimate h^2 via mid-parent regression (FIXED: keep true parent-offspring pairs)
# ------------------------------
rng = np.random.default_rng(0)

# 1) Sample parent indices for each offspring (random mating)
mom_idx = rng.integers(0, N_ind, size=N_ind)
dad_idx = rng.integers(0, N_ind, size=N_ind)

X_m = genotypes_parents[mom_idx]  # (N_ind, M_causal)
X_f = genotypes_parents[dad_idx]  # (N_ind, M_causal)

# 2) Mendelian transmission: each parent transmits one allele per locus
#    genotype 0 -> transmit 0, genotype 2 -> transmit 1, genotype 1 -> transmit Bernoulli(0.5)
def transmit_alleles(X_parent, rng):
    T = np.zeros_like(X_parent, dtype=int)
    T[X_parent == 2] = 1
    het = (X_parent == 1)
    T[het] = rng.binomial(1, 0.5, size=het.sum())
    # Otherwise, if T[X_parent == 0], T remains 0
    return T

T_m = transmit_alleles(X_m, rng)
T_f = transmit_alleles(X_f, rng)

genotypes_offspring = T_m + T_f  # (N_ind, M_causal), values in {0,1,2}

# 3) Offspring phenotype: same architecture + same V_E
Z_offspring = genotypes_offspring - 2 * allele_freqs
G_offspring = Z_offspring @ effect_sizes
E_offspring = rng.normal(0, np.sqrt(V_E), N_ind)
pheno_offspring = G_offspring + E_offspring

# 4) Mid-parent phenotype MUST use the same mom/dad that generated each offspring
## Averaging their phenotypes gives the expected genetic signal the child receives before environment and segregation noise.
mid_parent_pheno = (pheno[mom_idx] + pheno[dad_idx]) / 2

# 5) Regression slope (mid-parent): slope ≈ h^2  (DO NOT multiply by 2)
slope, intercept = np.polyfit(mid_parent_pheno, pheno_offspring, 1)

# 6) Plot
plt.figure(figsize=(8, 6))
plt.scatter(mid_parent_pheno, pheno_offspring, alpha=0.1)
plt.xlabel("Mid-parent Phenotype")
plt.ylabel("Offspring Phenotype")
plt.suptitle("Offspring Phenotype vs Mid-parent Phenotype")
plt.title(f"Regression slope (h^2 estimate): {slope:.3f}")
xline = np.linspace(mid_parent_pheno.min(), mid_parent_pheno.max(), 200)
plt.plot(xline, slope * xline + intercept, color="red")
plt.tight_layout()
plt.savefig("plots/offspring_vs_midparent.png", dpi=200)
# plt.show()

print(f"Estimated h^2 from mid-parent regression slope: {slope:.3f}")
