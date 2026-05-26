use crate::plot::visualize_surface_plotly;

mod plot;

// Параметры задачи для варианта 3: k = 3 => α = 0.6
const ALPHA: f64 = 0.6;
const EPS: f64 = 1e-4;
const MAX_ITER: usize = 200_000;

fn exact(x: f64, y: f64) -> f64 {
    let t = x + ALPHA;
    t * t / (1.0 + y)
}

fn f(x: f64, y: f64) -> f64 {
    let denom = 1.0 + y;
    let t = (x + ALPHA) / denom;
    2.0 / denom * (1.0 + t * t)
}

fn alpha(x: f64) -> f64 {
    exact(x, 0.0)
}

fn beta(x: f64) -> f64 {
    exact(x, 1.0)
}

fn gamma_0(y: f64) -> f64 {
    exact(0.0, y)
}

fn gamma_1(y: f64) -> f64 {
    exact(1.0, y)
}

fn alpha_xx(_x: f64) -> f64 {
    0.0
}

fn solve_jacobi(M: usize, N: usize) -> (Vec<Vec<f64>>, Vec<f64>, Vec<f64>, usize) {
    let hx = 1.0 / M as f64;
    let hy = 1.0 / N as f64;
    let x: Vec<f64> = (0..=M).map(|i| i as f64 * hx).collect();
    let y: Vec<f64> = (0..=N).map(|j| j as f64 * hy).collect();
    let mut u = vec![vec![0.0; N + 1]; M + 1];
    let mut u_new = vec![vec![0.0; N + 1]; M + 1];

    for i in 0..=M {
        u[i][0] = alpha(x[i]);
        u[i][N] = beta(x[i]);
    }
    for j in 0..=N {
        u[0][j] = gamma_0(y[j]);
        u[M][j] = gamma_1(y[j]);
    }

    let mut iter = 0;
    let mut max_diff = EPS + 1.0;

    while max_diff > EPS && iter < MAX_ITER {
        max_diff = 0.0;
        for i in 1..M {
            for j in 1..N {
                let val = (u[i - 1][j] + u[i + 1][j] + u[i][j - 1] + u[i][j + 1]) / 4.0
                    - hx * hy / 4.0 * f(x[i], y[j]);
                u_new[i][j] = val;
                let diff = (val - u[i][j]).abs();
                if diff > max_diff {
                    max_diff = diff;
                }
            }
        }
        for i in 1..M {
            for j in 1..N {
                u[i][j] = u_new[i][j];
            }
        }
        iter += 1;
    }
    (u, x, y, iter)
}

fn solve_seidel(M: usize, N: usize) -> (Vec<Vec<f64>>, Vec<f64>, Vec<f64>, usize) {
    let hx = 1.0 / M as f64;
    let hy = 1.0 / N as f64;
    let x: Vec<f64> = (0..=M).map(|i| i as f64 * hx).collect();
    let y: Vec<f64> = (0..=N).map(|j| j as f64 * hy).collect();
    let mut u = vec![vec![0.0; N + 1]; M + 1];

    for i in 0..=M {
        u[i][0] = alpha(x[i]);
        u[i][N] = beta(x[i]);
    }
    for j in 0..=N {
        u[0][j] = gamma_0(y[j]);
        u[M][j] = gamma_1(y[j]);
    }

    let mut iter = 0;
    let mut max_diff = EPS + 1.0;

    while max_diff > EPS && iter < MAX_ITER {
        max_diff = 0.0;
        for i in 1..M {
            for j in 1..N {
                let old = u[i][j];
                let new = (u[i - 1][j] + u[i + 1][j] + u[i][j - 1] + u[i][j + 1]) / 4.0
                    - hx * hy / 4.0 * f(x[i], y[j]);
                u[i][j] = new;
                let diff = (new - old).abs();
                if diff > max_diff {
                    max_diff = diff;
                }
            }
        }
        iter += 1;
    }
    (u, x, y, iter)
}

fn max_error(u: &Vec<Vec<f64>>, x: &[f64], y: &[f64]) -> f64 {
    let mut err = 0.0;
    for i in 0..x.len() {
        for j in 0..y.len() {
            let diff = (u[i][j] - exact(x[i], y[j])).abs();
            if diff > err {
                err = diff;
            }
        }
    }
    err
}

fn print_table(u: &Vec<Vec<f64>>, x: &[f64], y: &[f64], name: &str) {
    println!("\n=== {} (h = {:.3}) ===", name, x[1] - x[0]);
    print!("      y\\x |");
    for i in 0..x.len() {
        print!("{:8.3}", x[i]);
    }
    println!();
    println!("---------+{}", "-".repeat(11 * x.len()));
    for j in (0..y.len()).rev() {
        print!("y = {:.3} |", y[j]);
        for i in 0..x.len() {
            print!("{:8.5}", u[i][j]);
        }
        println!();
    }
}

fn main() {
    println!("=== Проверка точного решения ===");
    println!("Подстановка u(x,y) = (x+α)^2/(1+y) в уравнение (1):");
    println!("  ∂²u/∂x² = 2/(1+y)");
    println!("  ∂²u/∂y² = 2(x+α)^2/(1+y)^3");
    println!("  Сумма = 2/(1+y)·[1 + ((x+α)/(1+y))^2] — совпадает с правой частью.\n");

    let steps = [0.1, 0.05, 0.01];

    for &h in &steps {
        let M = (1.0 / h + 0.5) as usize;
        let N = M;
        println!("\n========================================");
        println!("Шаг h = {:.3}  (сетка {}×{})", h, M, N);
        println!("========================================");

        let (u_jac, x, y, iter_jac) = solve_jacobi(M, N);
        let err_jac = max_error(&u_jac, &x, &y);
        println!("\nМетод простой итерации (Якоби):");
        println!("  Число итераций = {}", iter_jac);
        println!("  Максимальная ошибка = {:.2e}", err_jac);

        let (u_seid, x, y, iter_seid) = solve_seidel(M, N);
        let err_seid = max_error(&u_seid, &x, &y);
        println!("\nМетод Зейделя:");
        println!("  Число итераций = {}", iter_seid);
        println!("  Максимальная ошибка = {:.2e}", err_seid);
        let theoretical =
            (M as f64).powi(2) / (std::f64::consts::PI * std::f64::consts::PI) * (-EPS.ln());
        println!("  Теоретическая оценка итераций = {:.1}", theoretical);

        if M <= 20 {
            print_table(&u_jac, &x, &y, "Метод Якоби");
            print_table(&u_seid, &x, &y, "Метод Зейделя");
        }

        let mut u_exact = vec![vec![0.0; N + 1]; M + 1];
        for i in 0..=M {
            for j in 0..=N {
                u_exact[i][j] = exact(x[i], y[j]);
            }
        }
        visualize_surface_plotly(&u_seid, &x, &y, "seidel.html");
        visualize_surface_plotly(&u_exact, &x, &y, "exact.html");
    }

    println!("\n=== Методы установления и продольно-поперечной прогонки ===");
    println!("1. Метод установления: стационарная задача Δu = f заменяется нестационарной");
    println!("   ∂u/∂t = Δu - f с теми же ГУ, и решение ищется как предел при t → ∞.");
    println!("2. Схема продольно-поперечной прогонки (ADI): на каждом временном шаге");
    println!("   решаются одномерные задачи прогонкой сначала по x, затем по y.");
    println!("   (E - τ/2·Λ_x) u^{{n+1/2}} = (E + τ/2·Λ_y) u^n + τ/2·f");
    println!("   (E - τ/2·Λ_y) u^{{n+1}} = (E + τ/2·Λ_x) u^{{n+1/2}} + τ/2·f.");
}

