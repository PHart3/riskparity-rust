// LDLT decomposition and associated solvers for linear systems

use crate::lin_alg::core::*;

// LDLT decomposition of a symmetric positive definite matrix
pub fn ldlt_decomp(mat : &SymMatrix, dim : usize) -> Option<(LowTriMatrix, Vector)> {
    let (mut l, mut d) : (LowTriMatrix, Vector) = (ident_mat_low_tri(dim), Vec::with_capacity(dim));
    let mut sum;
    for i in 0..dim {
	l[(i * (2 * dim - i + 1)) / 2] = 1.0;
    }
    let mut ind;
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

	if d[i] < TOL * max_diag_sym(mat, dim).max(1.0) {
	    return None;
	}
    }
    Some((l, d))
}

// solver for diagonal linear system Dx = b
pub fn diag_solver(diag : &Vector, vect : &Vector) -> Vector {
    let mut solution = Vec::new();
    let scale = diag.iter().map(|x| x.abs()).fold(0.0, f64::max).max(1.0);
    for (v, d) in vect.iter().zip(diag.iter()) {
        if d.abs() < TOL * scale {
            panic!("diag_solver: division by zero");
        }
        solution.push(v / d);
    }
    solution
}

// substitution solvers for full-rank triangular linear systems Ax = b

pub fn forw_subst(mat : &LowTriMatrix, vect : &mut [f64]) -> Vector {
    let dim = vect.len();
    let mut solution = Vec::with_capacity(dim);
    let mut d : f64;
    let scale = mat.iter().map(|x| x.abs()).fold(0.0, f64::max).max(1.0);
    for j in 0..dim {
	d = mat[(j * (2 * dim - j + 1)) / 2];
	if d.abs() < TOL * scale {
	    panic!("forw_subst: division by zero");
	}
	solution.push(vect[j] / d);
	for i in j + 1..dim {
	    vect[i] -= solution[j] * mat[j * (2 * dim - j + 1) / 2 + (i - j)];
	}
    }
    solution
}

// here we implicitly treat a given lower triangular matrix as its (upper triangular) transpose
pub fn back_subst(mat : &LowTriMatrix, vect : &mut [f64]) -> Vector {
    let dim = vect.len();
    let mut solution = vec![0.0; dim];
    let mut d : f64;
    let scale = mat.iter().map(|x| x.abs()).fold(0.0, f64::max).max(1.0);
    for j in (0..dim).rev() {
	d = mat[(j * (2 * dim - j + 1)) / 2];
	if d.abs() < TOL * scale {
	    panic!("back_subst: division by zero");
	}
	solution[j] = vect[j] / d;
	for i in 0..j {
	    vect[i] -= solution[j] * mat[i * (2 * dim - i + 1) / 2 + (j - i)];
	}
    }
    solution
}

// substitution solver for symmetric positive definite matrix
pub fn pos_def_solver(mat : &SymMatrix, vect : &mut [f64]) -> Vector {
    let Some((l, d)) = ldlt_decomp(mat, vect.len()) else { panic!("ldlt_decomp: given matrix is not positive definite"); };
    let sol1 = forw_subst(&l, vect);
    let mut sol2 = diag_solver(&d, &sol1);
    back_subst(&l, &mut sol2)
}
