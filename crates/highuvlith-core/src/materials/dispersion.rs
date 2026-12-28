use serde::{Deserialize, Serialize};

/// Sellmeier dispersion model: n^2 = 1 + sum_i(B_i * lambda^2 / (lambda^2 - C_i))
/// where lambda is in micrometers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SellmeierCoefficients {
    pub b: Vec<f64>,
    pub c: Vec<f64>,
}

impl SellmeierCoefficients {
    /// Evaluate refractive index at a given wavelength (in nm).
    pub fn refractive_index(&self, wavelength_nm: f64) -> crate::error::Result<f64> {
        let lambda_um = wavelength_nm * 1e-3;
        let lambda_sq = lambda_um * lambda_um;

        let mut n_sq = 1.0;
        for (bi, ci) in self.b.iter().zip(self.c.iter()) {
            let denom = lambda_sq - ci;
            if denom.abs() < 1e-20 {
                return Err(crate::error::LithographyError::NumericalError(format!(
                    "Sellmeier resonance at wavelength {:.4} nm (lambda^2 ~ C_i = {:.6})",
                    wavelength_nm, ci
                )));
            }
            n_sq += bi * lambda_sq / denom;
        }

        if n_sq < 0.0 {
            return Err(crate::error::LithographyError::NumericalError(format!(
                "Sellmeier gives unphysical n^2 = {:.6} at wavelength {:.4} nm",
                n_sq, wavelength_nm
            )));
        }

        Ok(n_sq.sqrt())
    }

    /// Evaluate dn/dlambda at a given wavelength (in nm). Returns dn/dlambda in 1/nm.
    pub fn dispersion(&self, wavelength_nm: f64) -> crate::error::Result<f64> {
        let lambda_um = wavelength_nm * 1e-3;
        let lambda_sq = lambda_um * lambda_um;

        let mut n_sq = 1.0;
        let mut dn_sq_dlambda = 0.0;
        for (bi, ci) in self.b.iter().zip(self.c.iter()) {
            let denom = lambda_sq - ci;
            if denom.abs() < 1e-20 {
                return Err(crate::error::LithographyError::NumericalError(format!(
                    "Sellmeier resonance at wavelength {:.4} nm (lambda^2 ~ C_i = {:.6})",
                    wavelength_nm, ci
                )));
            }
            n_sq += bi * lambda_sq / denom;
            // d(n^2)/d(lambda) = B_i * (-2 * lambda * C_i) / (lambda^2 - C_i)^2
            dn_sq_dlambda += bi * (-2.0 * lambda_um * ci) / (denom * denom);
        }

        if n_sq < 0.0 {
            return Err(crate::error::LithographyError::NumericalError(format!(
                "Sellmeier gives unphysical n^2 = {:.6} at wavelength {:.4} nm",
                n_sq, wavelength_nm
            )));
        }

        let n = n_sq.sqrt();
        // dn/dlambda_um = (1/(2n)) * dn^2/dlambda_um
        let dn_dlambda_um = dn_sq_dlambda / (2.0 * n);
        // Convert to per nm
        Ok(dn_dlambda_um * 1e-3)
    }
}

/// CaF2 Sellmeier coefficients: Malitson's fit (I. H. Malitson, Appl. Opt. 2,
/// 1103 (1963); measured 0.23-9.7 um; resonances at 50.3 nm, 100.4 nm and
/// 34.6 um), not the one of Daimon & Masumura (2002);
/// n = 1.43381 at 589.3 nm. Use in the VUV is an
/// extrapolation of the fit - it gives 1.5570 at 157.63 nm against ~1.559
/// measured. The materials database accepts 125-2000 nm.
pub fn caf2_sellmeier() -> SellmeierCoefficients {
    SellmeierCoefficients {
        b: vec![0.5675888, 0.4710914, 3.8484723],
        c: vec![0.00252643, 0.01007833, 1200.5560],
    }
}

/// MgF2 (ordinary ray) Sellmeier coefficients.
/// Reference: Dodge, Appl. Opt. 23, 1980 (1984).
pub fn mgf2_ordinary_sellmeier() -> SellmeierCoefficients {
    SellmeierCoefficients {
        b: vec![0.48755108, 0.39875031, 2.3120353],
        c: vec![0.00188217, 0.00886863, 566.13559],
    }
}

/// LiF Sellmeier coefficients.
/// Reference: Li, J. Phys. Chem. Ref. Data 5, 329 (1976).
pub fn lif_sellmeier() -> SellmeierCoefficients {
    SellmeierCoefficients {
        b: vec![0.92549, 6.96747],
        c: vec![0.00784, 566.0],
    }
}

/// BaF2 Sellmeier coefficients.
pub fn baf2_sellmeier() -> SellmeierCoefficients {
    SellmeierCoefficients {
        b: vec![0.643356, 0.506762, 3.8261],
        c: vec![0.00301679, 0.01294200, 2045.76],
    }
}

/// Fused silica (SiO2) Sellmeier coefficients: Malitson's fit (I. H.
/// Malitson, J. Opt. Soc. Am. 55, 1205 (1965); measured from 0.21 um).
/// Note: absorbs below ~165nm, only valid for DUV reference (the materials
/// database accepts 165-2000 nm).
pub fn sio2_sellmeier() -> SellmeierCoefficients {
    SellmeierCoefficients {
        b: vec![0.6961663, 0.4079426, 0.8974794],
        c: vec![0.00467914826, 0.01351206324, 97.93400254],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_caf2_at_157nm() {
        let sellmeier = caf2_sellmeier();
        let n = sellmeier.refractive_index(157.0).unwrap();
        // CaF2 at 157nm: n ~ 1.559
        assert_relative_eq!(n, 1.559, epsilon = 0.02);
    }

    #[test]
    fn test_caf2_at_visible() {
        let sellmeier = caf2_sellmeier();
        let n = sellmeier.refractive_index(589.0).unwrap(); // sodium D line
                                                            // CaF2 at 589nm: n ~ 1.434
        assert_relative_eq!(n, 1.434, epsilon = 0.005);
    }

    #[test]
    fn test_dispersion_negative() {
        let sellmeier = caf2_sellmeier();
        // Normal dispersion: dn/dlambda < 0
        let disp = sellmeier.dispersion(157.0).unwrap();
        assert!(disp < 0.0, "CaF2 should have normal dispersion at 157nm");
    }

    #[test]
    fn test_caf2_dispersion_steeper_at_vuv() {
        let sellmeier = caf2_sellmeier();
        let disp_157 = sellmeier.dispersion(157.0).unwrap().abs();
        let disp_589 = sellmeier.dispersion(589.0).unwrap().abs();
        // Dispersion is much steeper at VUV than visible
        assert!(disp_157 > disp_589 * 5.0);
    }

    #[test]
    fn test_mgf2_reasonable_index() {
        let sellmeier = mgf2_ordinary_sellmeier();
        let n = sellmeier.refractive_index(157.0).unwrap();
        // MgF2 at 157nm should have n > 1.3 (typical ~1.44 for ordinary ray)
        assert!(n > 1.3, "MgF2 at 157nm should have n > 1.3, got {}", n);
        assert!(n < 2.0, "MgF2 at 157nm should have n < 2.0, got {}", n);
    }

    #[test]
    fn test_sellmeier_resonance_error() {
        // Create a Sellmeier model with a resonance at a known wavelength.
        // Set C_i to the exact float value of (0.1)^2 so lambda_sq - C_i == 0.
        let lambda_um: f64 = 100.0 * 1e-3; // 0.1 um
        let c_resonance = lambda_um * lambda_um; // exact f64 value
        let sellmeier = SellmeierCoefficients {
            b: vec![1.0],
            c: vec![c_resonance],
        };
        let result = sellmeier.refractive_index(100.0);
        assert!(
            result.is_err(),
            "Should return NumericalError at resonance wavelength"
        );
    }
}
