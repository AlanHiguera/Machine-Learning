# 30/Septiembre
# Contexto, se tiene una distribucion exponencial(lambda) donde lambda 
# lambda mayor que 0, la a priori es una gamma(a,b) con a,b mayores que 0.
# se pide determinar la a posteriori y la predictiva a priori



import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar 

# Partamos simulando datos de la distribución exponencial
def simulate_exponential_data(lambda_true, n_samples):
    """
    Simula datos de una distribución exponencial
    
    Args:
        lambda_true: Parámetro verdadero de la distribución exponencial
        n_samples: Número de muestras a generar
    
    Returns:
        numpy array con las muestras generadas
    """
    return np.random.exponential(1/lambda_true, n_samples)

def gamma_posterior(data, alpha_prior, beta_prior):
    """
    Calcula los parámetros de la distribución a posteriori Gamma
    
    Para distribución exponencial con prior Gamma(α,β):
    Posterior es Gamma(α + n, β + Σx_i)
    
    Args:
        data: Datos observados
        alpha_prior: Parámetro α de la prior Gamma
        beta_prior: Parámetro β de la prior Gamma
    
    Returns:
        tuple: (alpha_posterior, beta_posterior)
    """
    n = len(data)
    sum_data = np.sum(data)
    
    alpha_post = alpha_prior + n
    beta_post = beta_prior + sum_data
    
    return alpha_post, beta_post

def predictive_prior(alpha, beta, x):
    """
    Calcula la predictiva a priori para nuevas observaciones
    
    Para exponencial con prior Gamma, la predictiva es:
    f(x) = (α * β^α) / (β + x)^(α + 1)
    
    Args:
        alpha, beta: Parámetros de la distribución Gamma prior
        x: Valores donde evaluar la predictiva
    
    Returns:
        Densidad predictiva evaluada en x
    """
    return (alpha * (beta ** alpha)) / ((beta + x) ** (alpha + 1))

def posterior_risk_L4(a, alpha_post, beta_post):
    """
    Calcula el riesgo posterior bajo la función de pérdida L(λ, a) = (λ - a)⁴
    
    Para una posterior Gamma(α, β), el riesgo es:
    R(a) = E[(λ - a)⁴] = E[λ⁴] - 4a*E[λ³] + 6a²*E[λ²] - 4a³*E[λ] + a⁴
    
    Momentos de Gamma(α, β):
    E[λᵏ] = (α + k - 1)! / (α - 1)! * β^(-k) para k entero positivo
    """
    # Momentos de la distribución Gamma(alpha_post, beta_post)
    E_lambda = alpha_post / beta_post
    E_lambda2 = (alpha_post * (alpha_post + 1)) / (beta_post ** 2)
    E_lambda3 = (alpha_post * (alpha_post + 1) * (alpha_post + 2)) / (beta_post ** 3)
    E_lambda4 = (alpha_post * (alpha_post + 1) * (alpha_post + 2) * (alpha_post + 3)) / (beta_post ** 4)
    
    # Riesgo posterior R(a) = E[(λ - a)⁴]
    risk = (E_lambda4 - 4*a*E_lambda3 + 6*(a**2)*E_lambda2 - 4*(a**3)*E_lambda + a**4)
    return risk

def bayes_estimator_L4(alpha_post, beta_post):
    """
    Encuentra el estimador de Bayes bajo la función de pérdida L(λ, a) = (λ - a)⁴
    
    Minimiza el riesgo posterior R(a) derivando respecto a 'a' e igualando a cero:
    dR/da = -4*E[λ³] + 12a*E[λ²] - 12a²*E[λ] + 4a³ = 0
    
    Args:
        alpha_post, beta_post: Parámetros de la posterior Gamma
    
    Returns:
        Estimador de Bayes óptimo
    """
    # Función objetivo: riesgo posterior
    def objective(a):
        return posterior_risk_L4(a, alpha_post, beta_post)
    
    # Minimizar el riesgo
    result = minimize_scalar(objective, bounds=(0, 10), method='bounded')
    
    return result.x, result.fun

def analytical_bayes_estimator_L4(alpha_post, beta_post):
    """
    Calcula analíticamente el estimador de Bayes para L(λ, a) = (λ - a)⁴
    
    La derivada del riesgo igualada a cero da una ecuación cúbica:
    a³ - 3*E[λ]*a² + 3*E[λ²]*a - E[λ³] = 0
    
    Para una Gamma, esto se puede resolver numéricamente.
    """
    # Momentos necesarios
    E_lambda = alpha_post / beta_post
    E_lambda2 = (alpha_post * (alpha_post + 1)) / (beta_post ** 2)
    E_lambda3 = (alpha_post * (alpha_post + 1) * (alpha_post + 2)) / (beta_post ** 3)
    
    # Coeficientes de la ecuación cúbica: a³ - 3μa² + 3μ₂a - μ₃ = 0
    coefficients = [1, -3*E_lambda, 3*E_lambda2, -E_lambda3]
    
    # Resolver la ecuación cúbica
    roots = np.roots(coefficients)
    
    # Seleccionar la raíz real y positiva
    real_roots = [r.real for r in roots if abs(r.imag) < 1e-10 and r.real > 0]
    
    if real_roots:
        return real_roots[0]
    else:
        # Fallback: usar optimización numérica
        result, _ = bayes_estimator_L4(alpha_post, beta_post)
        return result

def monte_carlo_posterior_risk(a, alpha_post, beta_post, n_samples=100000):
    """
    Calcula el riesgo posterior R(a) = E[(λ - a)⁴ | datos] usando Monte Carlo
    
    R(a) = ∫₀^∞ (λ - a)⁴ π(λ | datos) dλ
    
    Usando muestras de la posterior Gamma(α_post, β_post):
    R(a) ≈ (1/N) Σᵢ (λᵢ - a)⁴
    
    Args:
        a: Valor del estimador a evaluar
        alpha_post, beta_post: Parámetros de la posterior Gamma
        n_samples: Número de muestras Monte Carlo
    
    Returns:
        Aproximación Monte Carlo del riesgo
    """
    # Generar muestras de la distribución posterior Gamma
    lambda_samples = np.random.gamma(alpha_post, 1/beta_post, n_samples)
    
    # Calcular la función de pérdida para cada muestra
    losses = (lambda_samples - a) ** 4
    
    # El riesgo es la esperanza de las pérdidas
    risk = np.mean(losses)
    
    return risk

def monte_carlo_bayes_estimator_L4(alpha_post, beta_post, n_samples=100000, 
                                  search_bounds=(0.1, 10), n_grid=200):
    """
    Encuentra el estimador de Bayes usando Monte Carlo para evaluar el riesgo
    
    Evalúa R(a) en una grilla de valores y encuentra el mínimo
    
    Args:
        alpha_post, beta_post: Parámetros de la posterior
        n_samples: Número de muestras Monte Carlo para cada evaluación
        search_bounds: Rango de búsqueda para el estimador
        n_grid: Número de puntos en la grilla de búsqueda
    
    Returns:
        tuple: (estimador_optimo, riesgo_minimo, grilla_a, riesgos)
    """
    # Crear grilla de valores para evaluar
    a_grid = np.linspace(search_bounds[0], search_bounds[1], n_grid)
    
    # Calcular riesgo para cada valor en la grilla
    risks = []
    for a in a_grid:
        risk = monte_carlo_posterior_risk(a, alpha_post, beta_post, n_samples)
        risks.append(risk)
    
    risks = np.array(risks)
    
    # Encontrar el mínimo
    min_idx = np.argmin(risks)
    optimal_estimator = a_grid[min_idx]
    min_risk = risks[min_idx]
    
    return optimal_estimator, min_risk, a_grid, risks

def compare_risk_methods(alpha_post, beta_post, estimator_value):
    """
    Compara el cálculo del riesgo usando momentos analíticos vs Monte Carlo
    """
    # Método analítico
    analytical_risk = posterior_risk_L4(estimator_value, alpha_post, beta_post)
    
    # Método Monte Carlo con diferentes tamaños de muestra
    mc_samples = [1000, 10000, 100000, 1000000]
    mc_risks = []
    
    for n_samples in mc_samples:
        mc_risk = monte_carlo_posterior_risk(estimator_value, alpha_post, beta_post, n_samples)
        mc_risks.append(mc_risk)
    
    print(f"\nComparación de métodos para calcular R(a={estimator_value:.4f}):")
    print(f"Método analítico: {analytical_risk:.8f}")
    print("Método Monte Carlo:")
    for i, n in enumerate(mc_samples):
        error = abs(mc_risks[i] - analytical_risk)
        print(f"  {n:7d} muestras: {mc_risks[i]:.8f} (error: {error:.2e})")
    
    return analytical_risk, mc_risks

def credible_interval_equal_tails(alpha_post, beta_post, alpha=0.05):
    """
    Calcula el intervalo de credibilidad de colas iguales para la distribución posterior
    
    Para α = 0.05 (95% de credibilidad), calculamos los cuantiles 2.5% y 97.5%
    de la distribución Gamma(α_post, β_post)
    
    Args:
        alpha_post, beta_post: Parámetros de la posterior Gamma
        alpha: Nivel de significancia (por defecto 0.05 para 95% credibilidad)
    
    Returns:
        tuple: (limite_inferior, limite_superior, probabilidad_cobertura)
    """
    # Cuantiles para colas iguales
    lower_quantile = alpha / 2          # 2.5% para α=0.05
    upper_quantile = 1 - alpha / 2      # 97.5% para α=0.05
    
    # Calcular los límites usando la distribución Gamma
    # scipy.stats.gamma usa scale=1/beta (parametrización diferente)
    gamma_dist = stats.gamma(a=alpha_post, scale=1/beta_post)
    
    lower_limit = gamma_dist.ppf(lower_quantile)
    upper_limit = gamma_dist.ppf(upper_quantile)
    
    # Probabilidad de cobertura (debería ser 1-α)
    coverage_prob = gamma_dist.cdf(upper_limit) - gamma_dist.cdf(lower_limit)
    
    return lower_limit, upper_limit, coverage_prob

def credible_interval_hpd(alpha_post, beta_post, alpha=0.05, n_grid=10000):
    """
    Calcula el intervalo de credibilidad de máxima densidad posterior (HPD)
    
    El intervalo HPD es el intervalo de menor longitud que contiene 1-α probabilidad
    
    Args:
        alpha_post, beta_post: Parámetros de la posterior Gamma
        alpha: Nivel de significancia (por defecto 0.05 para 95% credibilidad)
        n_grid: Número de puntos para buscar el intervalo
    
    Returns:
        tuple: (limite_inferior, limite_superior, probabilidad_cobertura)
    """
    gamma_dist = stats.gamma(a=alpha_post, scale=1/beta_post)
    
    # Crear una grilla de valores
    lambda_min = gamma_dist.ppf(0.001)  # Muy cerca de 0
    lambda_max = gamma_dist.ppf(0.999)  # Muy cerca de 1
    lambda_grid = np.linspace(lambda_min, lambda_max, n_grid)
    
    # Calcular densidades
    densities = gamma_dist.pdf(lambda_grid)
    
    # Ordenar por densidad (de mayor a menor)
    sorted_indices = np.argsort(densities)[::-1]
    sorted_lambda = lambda_grid[sorted_indices]
    sorted_densities = densities[sorted_indices]
    
    # Calcular probabilidad acumulada
    delta_lambda = (lambda_max - lambda_min) / n_grid
    cumulative_prob = np.cumsum(sorted_densities * delta_lambda)
    
    # Encontrar el punto donde se alcanza 1-α probabilidad
    target_prob = 1 - alpha
    cutoff_idx = np.searchsorted(cumulative_prob, target_prob)
    
    # Valores de lambda que están en el HPD
    hpd_lambda_values = sorted_lambda[:cutoff_idx+1]
    
    # Los límites son el mínimo y máximo de estos valores
    lower_limit = np.min(hpd_lambda_values)
    upper_limit = np.max(hpd_lambda_values)
    
    # Verificar la probabilidad real
    coverage_prob = gamma_dist.cdf(upper_limit) - gamma_dist.cdf(lower_limit)
    
    return lower_limit, upper_limit, coverage_prob

def compare_credible_intervals(alpha_post, beta_post, alpha=0.05):
    """
    Compara diferentes tipos de intervalos de credibilidad
    """
    print(f"\n{'='*60}")
    print(f"INTERVALOS DE CREDIBILIDAD ({100*(1-alpha):.0f}% de credibilidad)")
    print(f"{'='*60}")
    
    # Intervalo de colas iguales
    et_lower, et_upper, et_coverage = credible_interval_equal_tails(alpha_post, beta_post, alpha)
    et_length = et_upper - et_lower
    
    print(f"\n1. INTERVALO DE COLAS IGUALES:")
    print(f"   Cuantiles: {100*alpha/2:.1f}% y {100*(1-alpha/2):.1f}%")
    print(f"   Límites: [{et_lower:.4f}, {et_upper:.4f}]")
    print(f"   Longitud: {et_length:.4f}")
    print(f"   Cobertura real: {100*et_coverage:.2f}%")
    
    # Intervalo HPD
    hpd_lower, hpd_upper, hpd_coverage = credible_interval_hpd(alpha_post, beta_post, alpha)
    hpd_length = hpd_upper - hpd_lower
    
    print(f"\n2. INTERVALO HPD (Máxima Densidad Posterior):")
    print(f"   Límites: [{hpd_lower:.4f}, {hpd_upper:.4f}]")
    print(f"   Longitud: {hpd_length:.4f}")
    print(f"   Cobertura real: {100*hpd_coverage:.2f}%")
    
    # Comparación
    print(f"\n3. COMPARACIÓN:")
    print(f"   Diferencia en longitud: {abs(et_length - hpd_length):.4f}")
    print(f"   Intervalo más corto: {'HPD' if hpd_length < et_length else 'Colas iguales'}")
    
    # Estadísticas adicionales de la posterior
    gamma_dist = stats.gamma(a=alpha_post, scale=1/beta_post)
    media = gamma_dist.mean()
    mediana = gamma_dist.median()
    moda = (alpha_post - 1) / beta_post if alpha_post > 1 else 0
    varianza = gamma_dist.var()
    
    print(f"\n4. ESTADÍSTICAS DE LA POSTERIOR:")
    print(f"   Media: {media:.4f}")
    print(f"   Mediana: {mediana:.4f}")
    print(f"   Moda: {moda:.4f}")
    print(f"   Desviación estándar: {np.sqrt(varianza):.4f}")
    
    return {
        'equal_tails': (et_lower, et_upper, et_length),
        'hpd': (hpd_lower, hpd_upper, hpd_length),
        'stats': {'mean': media, 'median': mediana, 'mode': moda, 'std': np.sqrt(varianza)}
    }

# Ejemplo de uso
if __name__ == "__main__":
    # Parámetros del problema
    lambda_true = 2.0  # Parámetro verdadero (desconocido en práctica)
    n_samples = 50     # Número de observaciones
    
    # Parámetros de la prior Gamma(α, β)
    alpha_prior = 6.0
    beta_prior = 2.0
    
    # 1. Generar datos
    data = simulate_exponential_data(lambda_true, n_samples)
    print(f"Datos simulados: {data[:10]}...")  # Mostrar primeros 10
    print(f"Media muestral: {np.mean(data):.3f}")
    print(f"Media teórica: {1/lambda_true:.3f}")
    
    # 2. Calcular posterior
    alpha_post, beta_post = gamma_posterior(data, alpha_prior, beta_prior)
    print(f"\nPrior: Gamma({alpha_prior}, {beta_prior})")
    print(f"Posterior: Gamma({alpha_post:.1f}, {beta_post:.3f})")
    
    # 3. Estimación del parámetro lambda
    lambda_posterior_mean = alpha_post / beta_post
    print(f"\nEstimación posterior de λ: {lambda_posterior_mean:.3f}")
    print(f"Valor verdadero de λ: {lambda_true}")
    
    # 4. Evaluación de la predictiva a priori
    x_vals = np.linspace(0.1, 5, 100)
    predictive_vals = predictive_prior(alpha_prior, beta_prior, x_vals)
    
    print(f"\nPredictiva a priori calculada para {len(x_vals)} puntos")
    
    # 5. Calcular el estimador de Bayes bajo L(λ, a) = (λ - a)⁴
    print("\n" + "="*50)
    print("ESTIMADOR DE BAYES BAJO FUNCIÓN DE PÉRDIDA L(λ, a) = (λ - a)⁴")
    print("="*50)
    
    # Método 1: Optimización numérica
    bayes_est_numeric, min_risk = bayes_estimator_L4(alpha_post, beta_post)
    print(f"Estimador de Bayes (optimización numérica): {bayes_est_numeric:.4f}")
    print(f"Riesgo mínimo: {min_risk:.6f}")
    
    # Método 2: Solución analítica (ecuación cúbica)
    bayes_est_analytic = analytical_bayes_estimator_L4(alpha_post, beta_post)
    print(f"Estimador de Bayes (solución analítica): {bayes_est_analytic:.4f}")
    
    # Método 3: Monte Carlo
    print(f"\n{'='*30}")
    print("MÉTODO MONTE CARLO")
    print(f"{'='*30}")
    
    mc_estimator, mc_risk, a_grid, risk_grid = monte_carlo_bayes_estimator_L4(
        alpha_post, beta_post, n_samples=50000, n_grid=100)
    print(f"Estimador de Bayes (Monte Carlo): {mc_estimator:.4f}")
    print(f"Riesgo mínimo (Monte Carlo): {mc_risk:.6f}")
    
    # Comparar métodos de cálculo de riesgo
    compare_risk_methods(alpha_post, beta_post, bayes_est_numeric)
    
    # Comparación con otros estimadores
    print(f"\nComparación de estimadores:")
    print(f"- Media posterior (L₂): {lambda_posterior_mean:.4f}")
    print(f"- Estimador Bayes analítico (L₄): {bayes_est_numeric:.4f}")
    print(f"- Estimador Bayes Monte Carlo (L₄): {mc_estimator:.4f}")
    print(f"- Valor verdadero λ: {lambda_true:.4f}")
    
    # Evaluar riesgo para diferentes estimadores
    risk_mean = posterior_risk_L4(lambda_posterior_mean, alpha_post, beta_post)
    risk_bayes = posterior_risk_L4(bayes_est_numeric, alpha_post, beta_post)
    risk_true = posterior_risk_L4(lambda_true, alpha_post, beta_post)
    
    print(f"\nRiesgos bajo función L₄:")
    print(f"- Media posterior: {risk_mean:.6f}")
    print(f"- Estimador Bayes: {risk_bayes:.6f}")
    print(f"- Valor verdadero: {risk_true:.6f}")
    
    # 7. Calcular intervalos de credibilidad
    credible_results = compare_credible_intervals(alpha_post, beta_post, alpha=0.05)
    
    # 6. Visualización de la función de riesgo
    plt.figure(figsize=(15, 10))
    
    # Subplot 1: Función de riesgo - Comparación analítica vs Monte Carlo
    plt.subplot(2, 2, 1)
    a_vals = np.linspace(0.5, 4, 200)
    risks_analytical = [posterior_risk_L4(a, alpha_post, beta_post) for a in a_vals]
    
    plt.plot(a_vals, risks_analytical, 'b-', linewidth=2, label='R(a) Analítico')
    plt.plot(a_grid, risk_grid, 'r--', linewidth=1, alpha=0.7, label='R(a) Monte Carlo')
    plt.axvline(bayes_est_numeric, color='red', linestyle='--', 
                label=f'Est. Bayes Analítico: {bayes_est_numeric:.3f}')
    plt.axvline(mc_estimator, color='purple', linestyle=':', 
                label=f'Est. Bayes Monte Carlo: {mc_estimator:.3f}')
    plt.axvline(lambda_posterior_mean, color='green', linestyle='--', 
                label=f'Media posterior: {lambda_posterior_mean:.3f}')
    plt.axvline(lambda_true, color='orange', linestyle='--', 
                label=f'Valor verdadero: {lambda_true:.3f}')
    
    plt.xlabel('Estimador a')
    plt.ylabel('Riesgo R(a)')
    plt.title('Función de Riesgo Posterior\nL(λ, a) = (λ - a)⁴')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Subplot 2: Distribuciones prior y posterior con intervalos de credibilidad
    plt.subplot(2, 2, 2)
    lambda_vals = np.linspace(0.1, 6, 200)
    
    prior_vals = stats.gamma.pdf(lambda_vals, alpha_prior, scale=1/beta_prior)
    posterior_vals = stats.gamma.pdf(lambda_vals, alpha_post, scale=1/beta_post)
    
    plt.plot(lambda_vals, prior_vals, 'b--', label='Prior Gamma')
    plt.plot(lambda_vals, posterior_vals, 'r-', label='Posterior Gamma')
    plt.axvline(lambda_true, color='orange', linestyle=':', label='Valor verdadero')
    plt.axvline(bayes_est_numeric, color='red', linestyle='--', label='Est. Bayes L₄')
    
    # Agregar intervalos de credibilidad
    et_lower, et_upper, et_length = credible_results['equal_tails']
    hpd_lower, hpd_upper, hpd_length = credible_results['hpd']
    
    # Intervalo de colas iguales
    plt.axvspan(et_lower, et_upper, alpha=0.2, color='green', 
                label=f'IC 95% Colas iguales [{et_lower:.3f}, {et_upper:.3f}]')
    
    # Intervalo HPD (si es diferente)
    if abs(hpd_length - et_length) > 0.001:
        plt.axvspan(hpd_lower, hpd_upper, alpha=0.2, color='purple',
                    label=f'IC 95% HPD [{hpd_lower:.3f}, {hpd_upper:.3f}]')
    
    plt.xlabel('λ')
    plt.ylabel('Densidad')
    plt.title('Distribuciones e Intervalos de Credibilidad')
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    
    # Subplot 3: Datos observados
    plt.subplot(2, 2, 3)
    plt.hist(data, bins=15, density=True, alpha=0.7, color='skyblue', 
             label='Datos observados')
    
    # Superponer la densidad exponencial teórica
    x_exp = np.linspace(0, max(data), 100)
    y_exp_true = lambda_true * np.exp(-lambda_true * x_exp)
    y_exp_est = bayes_est_numeric * np.exp(-bayes_est_numeric * x_exp)
    
    plt.plot(x_exp, y_exp_true, 'orange', linewidth=2, label=f'Exp({lambda_true})')
    plt.plot(x_exp, y_exp_est, 'red', linewidth=2, label=f'Exp({bayes_est_numeric:.3f})')
    
    plt.xlabel('x')
    plt.ylabel('Densidad')
    plt.title('Datos vs Modelo Ajustado')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Subplot 4: Predictiva a priori
    plt.subplot(2, 2, 4)
    plt.plot(x_vals, predictive_vals, 'purple', linewidth=2)
    plt.xlabel('x')
    plt.ylabel('Densidad predictiva')
    plt.title('Predictiva a Priori')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('bayesian_analysis_L4.png', dpi=300, bbox_inches='tight')
    plt.show()

#Determine los intervalos de credibilidad para alfa = 5%
#los dos intervalos tanto los de cola como 


##Determine intervalos predictivos A POSTERIORI con alfa = 5%