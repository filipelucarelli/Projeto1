import random
import copy
import sys
import numpy as np

# A classe Particle encapsula as propriedades de cada partícula do enxame.
class Particle:
    """Uma solução candidata no espaço de busca."""
    def __init__(self, fitness_function, dim, bounds, seed):
        self.rnd = random.Random(seed)
        
        # 'bounds' deve ser uma lista de tuplas [(min, max),...].
        minx = np.array([b for b in bounds])
        maxx = np.array([b for b in bounds])
        
        # Inicialização da posição e velocidade aleatoriamente.
        # A posição representa a solução atual.
        self.position = self.rnd.uniform(minx, maxx)
        # A velocidade determina a direção e magnitude do próximo movimento.
        self.velocity = np.zeros(dim)
        
        # Avalia a aptidão inicial da partícula.
        self.fitness = fitness_function(self.position)
        
        # A melhor posição pessoal ('pbest') é inicialmente a posição de partida.
        self.best_part_pos = self.position.copy()
        self.best_part_fitnessVal = self.fitness
        
    def update_velocity(self, gbest_position, w, c1, c2):
        # Componentes aleatórios para o fator cognitivo e social.
        r1 = self.rnd.random()
        r2 = self.rnd.random()
        
        # Componente de inércia: a velocidade anterior da partícula.
        inertia_velocity = w * self.velocity
        
        # Componente cognitiva: a atração da partícula por sua melhor posição pessoal.
        cognitive_velocity = c1 * r1 * (self.best_part_pos - self.position)
        
        # Componente social: a atração da partícula pela melhor posição global do enxame.
        social_velocity = c2 * r2 * (gbest_position - self.position)
        
        # A nova velocidade é a soma dos três componentes.
        self.velocity = inertia_velocity + cognitive_velocity + social_velocity

    def update_position(self, fitness_function, bounds):
        # A nova posição é a posição atual mais a nova velocidade.
        self.position += self.velocity
        
        # 'bounds' deve ser uma lista de tuplas [(min, max),...].
        minx = np.array([b for b in bounds])
        maxx = np.array([b for b in bounds])
        
        # Clipa a posição para garantir que permaneça dentro dos limites definidos.
        self.position = np.clip(self.position, minx, maxx)
        
        # Avalia a aptidão da nova posição.
        self.fitness = fitness_function(self.position)
        
        # Atualiza a melhor posição pessoal ('pbest') se a nova aptidão for melhor.
        if self.fitness < self.best_part_fitnessVal:
            self.best_part_fitnessVal = self.fitness
            self.best_part_pos = self.position.copy()

# A função de aptidão que o PSO tentará minimizar.
# A Função Esfera é ideal por ser unímoda e ter um mínimo conhecido em (0, 0,..., 0).
def fitness_sphere(position):
    """Calcula a soma dos quadrados de cada dimensão."""
    return np.sum(position**2)

# O algoritmo principal de Otimização por Enxame de Partículas.
def pso(fitness_function, dim, bounds, num_particles, max_iter, w=0.729, c1=1.49445, c2=1.49445):
    """
    Executa o algoritmo PSO para encontrar a melhor solução.
    
    Args:
        fitness_function (callable): A função objetivo a ser minimizada.
        dim (int): O número de dimensões do problema.
        bounds (list): Uma lista de tuplas (min, max) para cada dimensão.
        num_particles (int): O número de partículas no enxame.
        max_iter (int): O número máximo de iterações.
        w (float): Peso de inércia.
        c1 (float): Fator de aceleração cognitiva.
        c2 (float): Fator de aceleração social.
        
    Returns:
        tuple: A melhor posição encontrada e seu valor de aptidão.
    """
    
    # Cria o enxame de partículas, inicializando cada uma.
    swarm = [Particle(fitness_function, dim, bounds, i) for i in range(num_particles)]

    # Inicializa a melhor posição global e sua aptidão.
    gbest_position = None
    gbest_fitnessVal = sys.float_info.max

    # Itera sobre cada partícula para encontrar a melhor posição global inicial.
    for particle in swarm:
        if particle.fitness < gbest_fitnessVal:
            gbest_fitnessVal = particle.fitness
            gbest_position = particle.position.copy()
            
    # O loop principal de otimização.
    for i in range(max_iter):
        
        # Imprime o progresso a cada 10 iterações.
        if i % 10 == 0:
            print(f"Iteração {i+1}: melhor aptidão global = {gbest_fitnessVal:.6f}")
            
        # Para cada partícula, atualiza a velocidade e a posição,
        # e então verifica se há uma nova melhor posição pessoal ou global.
        for particle in swarm:
            # 1. Atualiza a velocidade da partícula.
            particle.update_velocity(gbest_position, w, c1, c2)
            
            # 2. Atualiza a posição da partícula.
            particle.update_position(fitness_function, bounds)
            
            # 3. Verifica se a nova posição é a nova melhor posição global.
            if particle.fitness < gbest_fitnessVal:
                gbest_fitnessVal = particle.fitness
                gbest_position = particle.position.copy()

    return gbest_position, gbest_fitnessVal

# Exemplo de uso
if __name__ == "__main__":
    
    # Define os parâmetros do problema.
    dim = 3 # Três dimensões para a Função Esfera.
    num_particles = 50
    max_iter = 100
    
    # Define os limites de busca.
    # O mínimo da função Esfera está em (0,0,0), então os limites
    # devem conter essa área.
    bounds = [(-10, 10)] * dim 
    
    print("\nIniciando a otimização da Função Esfera com PSO...")
    print(f"Objetivo: minimizar a função em {dim} variáveis.")
    print(f"O mínimo global conhecido é 0.0 em {tuple([0.0]*dim)}.")
    
    # Executa o algoritmo.
    best_position, best_value = pso(
        fitness_function=fitness_sphere, 
        dim=dim, 
        bounds=bounds,
        num_particles=num_particles, 
        max_iter=max_iter
    )
    
    print("\nOtimização por PSO concluída.")
    print("\nMelhor solução encontrada:")
    print(f"Posição: {np.round(best_position, 6)}")
    print(f"Aptidão: {best_value:.6f}")