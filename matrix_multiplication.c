#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

// Dynamically allocate a 2D matrix as a flat array
double **alloc_matrix(int rows, int cols) {
    double *data = (double *)malloc((size_t)rows * cols * sizeof(double));
    double **mat  = (double **)malloc(rows * sizeof(double *));
    for (int i = 0; i < rows; i++)
        mat[i] = &data[(size_t)i * cols];
    return mat;
}

void free_matrix(double **mat) {
    free(mat[0]);   // free the contiguous data block
    free(mat);      // free the row pointer array
}

void init_matrix(double **mat, int rows, int cols, int seed) {
    srand(seed);
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++)
            mat[i][j] = (double)(rand() % 10);
}

void print_matrix(const char *name, double **mat, int rows, int cols) {
    printf("%s:\n", name);
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++)
            printf("%8.2f ", mat[i][j]);
        printf("\n");
    }
    printf("\n");
}

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Matrix dimensions: A (M x K), B (K x N), C (M x N)
    int M = 4, K = 4, N = 4;

    // Allow dimensions to be passed as command-line arguments
    if (argc == 4) {
        M = atoi(argv[1]);
        K = atoi(argv[2]);
        N = atoi(argv[3]);
    }

    if (M % size != 0 && rank == 0) {
        fprintf(stderr,
                "Warning: M (%d) is not divisible by number of processes (%d). "
                "Using uneven distribution.\n", M, size);
    }

    // Number of rows per process (the last process may get fewer)
    int base_rows = M / size;
    int remainder  = M % size;
    int local_rows = base_rows + (rank < remainder ? 1 : 0);

    // Row offset of this process's block in the global matrix
    int offset = rank * base_rows + (rank < remainder ? rank : remainder);

    // Allocate local matrices
    double **A_local = alloc_matrix(local_rows, K);  // local rows of A
    double **B       = alloc_matrix(K, N);           // full B on every process
    double **C_local = alloc_matrix(local_rows, N);  // local rows of C

    // Root initializes A and B
    double **A_full = NULL;
    if (rank == 0) {
        A_full = alloc_matrix(M, K);
        init_matrix(A_full, M, K, 1);
        init_matrix(B, K, N, 2);

        if (M <= 8 && K <= 8 && N <= 8) {
            print_matrix("Matrix A", A_full, M, K);
            print_matrix("Matrix B", B, K, N);
        }
    }

    // Send row counts and offsets from root to all processes
    int *rows_per_proc = NULL, *offsets = NULL;
    if (rank == 0) {
        rows_per_proc = (int *)malloc(size * sizeof(int));
        offsets       = (int *)malloc(size * sizeof(int));
        for (int p = 0; p < size; p++) {
            rows_per_proc[p] = base_rows + (p < remainder ? 1 : 0);
            offsets[p]       = p * base_rows + (p < remainder ? p : remainder);
        }
    }
    int my_rows = 0, my_offset = 0;
    MPI_Scatter(rows_per_proc, 1, MPI_INT, &my_rows,   1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Scatter(offsets,       1, MPI_INT, &my_offset, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // Scatter rows of A (row-major, K elements per row)
    int *sendcounts = NULL, *displs = NULL;
    if (rank == 0) {
        sendcounts = (int *)malloc(size * sizeof(int));
        displs     = (int *)malloc(size * sizeof(int));
        for (int p = 0; p < size; p++) {
            sendcounts[p] = rows_per_proc[p] * K;
            displs[p]     = offsets[p] * K;
        }
    }
    MPI_Scatterv(rank == 0 ? A_full[0] : NULL, sendcounts, displs, MPI_DOUBLE,
                 A_local[0], local_rows * K, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Broadcast B so every process has a full copy
    MPI_Bcast(B[0], K * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Local matrix multiplication: C_local = A_local * B
    for (int i = 0; i < local_rows; i++) {
        for (int j = 0; j < N; j++) {
            double sum = 0.0;
            for (int k = 0; k < K; k++)
                sum += A_local[i][k] * B[k][j];
            C_local[i][j] = sum;
        }
    }

    // Gather all row blocks of C back to root
    double **C_full = NULL;
    if (rank == 0)
        C_full = alloc_matrix(M, N);

    MPI_Gatherv(C_local[0], local_rows * N, MPI_DOUBLE,
                rank == 0 ? C_full[0] : NULL,
                sendcounts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Root prints the result
    if (rank == 0) {
        if (M <= 8 && K <= 8 && N <= 8)
            print_matrix("Matrix C = A * B", C_full, M, N);

        // Verification against a serial computation
        double **C_ref = alloc_matrix(M, N);
        for (int i = 0; i < M; i++)
            for (int j = 0; j < N; j++) {
                double sum = 0.0;
                for (int k = 0; k < K; k++)
                    sum += A_full[i][k] * B[k][j];
                C_ref[i][j] = sum;
            }

        double max_err = 0.0;
        for (int i = 0; i < M; i++)
            for (int j = 0; j < N; j++) {
                double err = C_full[i][j] - C_ref[i][j];
                if (err < 0) err = -err;
                if (err > max_err) max_err = err;
            }

        free_matrix(C_ref);
        free_matrix(C_full);
        free_matrix(A_full);
        free(rows_per_proc);
        free(offsets);
        free(sendcounts);
        free(displs);
    }

    free_matrix(A_local);
    free_matrix(B);
    free_matrix(C_local);

    MPI_Finalize();
    return 0;
}        
