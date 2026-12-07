// LDLT decomposition and associated solvers for linear systems

use super::core::{LowTriMatrix, SymMatrix, TOL, Vector, ident_mat_low_tri, max_diag_sym};

// LDLT decomposition of a positive definite matrix
fn ldlt_decomp(mat : &SymMatrix, dim : usize) -> Option<(LowTriMatrix, Vector)> {
    let (mut l, mut d) : (LowTriMatrix, Vector) = (ident_mat_low_tri(dim), Vec::with_capacity(dim));
    let mut sum;
    for i in 0..dim {
	l[(i * (2 * dim - i + 1)) / 2] = 1.0;
    }
    let mut ind;
    let scale = max_diag_sym(mat, dim);
    if !scale.is_finite() || scale <= 0.0 {
	return None;
    }
    for i in 0..dim {
	for j in 0..i {
	    sum = 0.0;
	    for k in 0..j {
		sum = (l[k * (2 * dim - k + 1) / 2 + (i - k)] * l[k * (2 * dim - k + 1) / 2 + (j - k)]).mul_add(d[k], sum);
	    }
	    l[j * (2 * dim - j + 1) / 2 + (i - j)] = (mat[(i * (i + 1)) / 2 + j] - sum) / d[j]
	}
	
	sum = 0.0;
	for k in 0..i {
	    ind = k * (2 * dim - k + 1) / 2 + (i - k);
	    sum = (l[ind] * l[ind]).mul_add(d[k], sum);
	}
	d.push(mat[(i * i + 3 * i) / 2] - sum);

	if !d[i].is_finite() || d[i] <= TOL * scale {
	    return None;
	}
    }
    Some((l, d))
}

// solver for diagonal linear system Dx = b
fn diag_solver(diag : &Vector, vect : &Vector) -> Vector {
    let mut solution = Vec::new();
    let scale = diag.iter().map(|x| x.abs()).fold(0.0, f64::max);
    for (v, d) in vect.iter().zip(diag.iter()) {
        if !d.is_finite() || d.abs() <= TOL * scale {
            panic!("diag_solver: invalid division by diagonal element");
        }
        solution.push(v / d);
    }
    solution
}

// substitution solvers for full-rank triangular linear systems Ax = b

fn forw_subst(mat : &LowTriMatrix, vect : &mut [f64]) -> Vector {
    let dim = vect.len();
    let mut solution = Vec::with_capacity(dim);
    let mut d : f64;
    let scale = mat.iter().map(|x| x.abs()).fold(0.0, f64::max);
    for j in 0..dim {
	d = mat[(j * (2 * dim - j + 1)) / 2];
	if !d.is_finite() || d.abs() <= TOL * scale {
            panic!("forw_subst: invalid division by diagonal element");
        }
	solution.push(vect[j] / d);
	for i in j + 1..dim {
	    vect[i] -= solution[j] * mat[j * (2 * dim - j + 1) / 2 + (i - j)];
	}
    }
    solution
}

// here we implicitly treat a given lower triangular matrix as its (upper triangular) transpose
fn back_subst(mat : &LowTriMatrix, vect : &mut [f64]) -> Vector {
    let dim = vect.len();
    let mut solution = vec![0.0; dim];
    let mut d : f64;
    let scale = mat.iter().map(|x| x.abs()).fold(0.0, f64::max);
    for j in (0..dim).rev() {
	d = mat[(j * (2 * dim - j + 1)) / 2];
	if !d.is_finite() || d.abs() <= TOL * scale {
            panic!("back_subst: invalid division by diagonal element");
        }
	solution[j] = vect[j] / d;
	for i in 0..j {
	    vect[i] -= solution[j] * mat[i * (2 * dim - i + 1) / 2 + (j - i)];
	}
    }
    solution
}

pub(crate) fn try_pos_def_solver(mat : &SymMatrix, vect : &mut [f64]) -> Option<Vector> {
    let (l, d) = ldlt_decomp(mat, vect.len())?; // fails if the matrix is not numerically positive definite
    let sol1 = forw_subst(&l, vect);
    let mut sol2 = diag_solver(&d, &sol1);
    Some(back_subst(&l, &mut sol2))
}
