// core linear algebra machinery

// default tolerance level
pub const TOL: f64 = 1e-10;

pub type Vector = Vec<f64>;

/// Column-major dense matrix stored as a flat vector: entry (row, col) is at col * row_dim + row.
/// Rectangular operations take the row dimension explicitly.
pub type Matrix = Vector;

// we represent symmetric matrices as lower row-major packed vectors
pub type SymMatrix = Vec<f64>;

// quadratic form x^TSx for a symmetric matrix S
pub fn quad_form(mat : &SymMatrix, vec : &Vector) -> f64 {
    let dim : usize = vec.len();
    let mut sum = 0.0;
    for i in 0..dim {
	let mut row_vec_sum = 0.0;
	let row_idx = (i * i + i) / 2;
	for n in 0..=i {
	    row_vec_sum += vec[n] * mat[row_idx + n];
	}
	for n in i + 1..dim {
	    row_vec_sum += vec[n] * mat[(n * n + n) / 2 + i];
	}
	sum += vec[i] * row_vec_sum;
    }
    sum
}

// max diagonal element of a symmetric matrix
pub fn max_diag_sym(mat : &SymMatrix, dim : usize) -> f64 {
    let mut max : f64 = mat.first().unwrap_or(&0.0).abs();
    for i in 1..dim {
        let diag = mat[(i * i + 3 * i) / 2].abs();
	if max < diag {
            max = diag
        }
    }
    max
}

// column-major lower triangular matrix stored as a flat vector
pub type LowTriMatrix = Vector;

// lower triangular identity matrix
pub fn ident_mat_low_tri(dim: usize) -> LowTriMatrix {
    let mut result = Vec::new();
    for i in 0..dim {
        result.push(1.0);
        for _ in 1..dim - i {
            result.push(0.0);
        }
    }
    result
}

/// Computes the inner product of two vectors.
#[inline]
pub fn dot_prod(vect1: &[f64], vect2: &[f64]) -> f64 {
    let mut prod = 0.0;
    for (e1, e2) in vect1.iter().zip(vect2.iter()) {
        prod = e1.mul_add(*e2, prod);
    }
    prod
}

/// Computes the Euclidean norm of a vector.
#[inline]
pub fn euclid_norm(vect: &[f64]) -> f64 {
    dot_prod(vect, vect).sqrt()
}

/// Returns the packed Gram matrix AᵀA and its trace for a column-major matrix A.
pub fn matrix_gram_trace(mat: &Matrix, row_dim: usize) -> (SymMatrix, f64) {
    assert!(row_dim > 0);
    assert_eq!(mat.len() % row_dim, 0);
    let col_dim = mat.len() / row_dim;
    let (mut gram, mut trace) = (Vec::with_capacity(col_dim * (col_dim + 1) / 2), 0.0);
    for (n, col2) in mat.chunks_exact(row_dim).enumerate() {
        for col1 in mat[..n * row_dim].chunks_exact(row_dim) {
            gram.push(dot_prod(col1, col2));
        }
        let diag = dot_prod(col2, col2);
        gram.push(diag);
        trace += diag;
    }
    (gram, trace)
}

/// Computes the squared Frobenius norm of a packed symmetric matrix.
pub fn frob_normsqd_sym(mat: &SymMatrix, dim: usize) -> f64 {
    let mut sum = 0.0;
    let mut start = 0;
    for row in 0..dim {
        let diag = start + row;
        for &entry in &mat[start..diag] {
            sum += entry * entry * 2.0;
        }
        sum = mat[diag].mul_add(mat[diag], sum);
        start = diag + 1;
    }
    sum
}
