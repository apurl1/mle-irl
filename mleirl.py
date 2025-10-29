
import math
import random
from typing import List, Tuple, Any
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.init as init
from abc import ABC, abstractmethod
from pathlib import Path
import numpy as np

class SAPair:
    """Represents a State-Action pair for use in sets (unseenSA)."""
    def __init__(self, s: int, a: int):
        self.s = s
        self.a = a
    
    def __eq__(self, other):
        # Comparison for set membership
        return isinstance(other, SAPair) and self.s == other.s and self.a == other.a
        
    def __hash__(self):
        # Hashing based on the tuple (s, a)
        return hash((self.s, self.a))

class GWFeatures:
    """
    Maps (s, a) to a feature vector.
    """
    def __init__(self, state_space: int, action_space: int, num_params: int):
        self.numParameters = num_params
        # fv[state][action][param] is the feature vector
        self.fv = torch.rand(state_space, action_space, num_params) 
        
    def featureVector(self, s: int, a: int) -> torch.Tensor:
        """Returns the feature vector f(s, a) as a tensor of size [num_params]"""
        # Initialize the feature vector with zeros
        fv = [0.0] * self.numParameters

        # --- Feature 0 (Index 0): top-right: yellow (ns == 4) ---
        if s == 4:
            fv[0] = 1.0

        # --- Feature 1 (Index 1): top-left: green (ns == 0) ---
        if s == 0:
            fv[1] = 1.0

        # --- Feature 2 (Index 2): bottom-left: red (ns == 20) ---
        if s == 20:
            fv[2] = 1.0

        # --- Feature 3 (Index 3): bottom-right: pink (ns == 24) ---
        if s == 24:
            fv[3] = 1.0

        # --- Feature 4 (Index 4): blue (ns == 1 || ns == 8 || ... ) ---
        blue_states = [1, 8, 11, 18, 21]
        if s in blue_states:
            fv[4] = 1.0
        self.fv[s, a] = torch.tensor(fv)
        return torch.tensor(fv)

class FWFeatures:
    """
    Maps (s, a) to a feature vector.
    """
    def __init__(self, state_space: int, action_space: int, num_params: int):
        self.numParameters = num_params
        # fv[state][action][param] is the feature vector
        self.fv = torch.rand(state_space, action_space, num_params) 
        
    def featureVector(self, s: int, a: int) -> torch.Tensor:
        """Returns the feature vector f(s, a) as a tensor of size [num_params]"""
        # Initialize the feature vector with zeros
        fv = [0.0] * self.numParameters

        if ((s >= 500 and s <=624) or (s >=1125 and s <= 1249)) and (a >= 3):
            fv[0] = 0.0
        else:
            fv[0] = 1.0

        if a > 1:
            fv[1] = 1.0

        if ((s > 624) and (a >= 3)):
            fv[2] = 1.0

        self.fv[s, a] = torch.tensor(fv)
        return torch.tensor(fv)

class Trajectories:
    """Represents a single expert demonstration trajectory."""
    def __init__(self, states: List[int], actions: List[int]):
        # Convert state/action sequences to torch tensors
        self.stateSequence = torch.tensor(states, dtype=torch.long)
        self.actionSequence = torch.tensor(actions, dtype=torch.long)

def read_state_actions(dirpath: str) -> List[Trajectories]:
    """
    Reads a text file where each line contains a state and an action,
    separated by whitespace, and returns a list of Trajectories.

    Args:
        dirpath: The folder to the input expert trajectory files.

    Returns:
        A list of Trajectories.
    """
    path = Path(dirpath)
    trajs = []
    for file_path in path.glob('*'):  # rglob for recursive, glob for non-recursive
        if file_path.is_file():
            try:
                with open(file_path, 'r') as f:
                    states = []
                    actions = []
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) == 2:
                            try:
                                state = int(parts[0])
                                action = int(parts[1])
                                states.append(state)
                                actions.append(action)
                            except ValueError:
                                print(f"Warning: Could not convert data to integers on line: '{line.strip()}'")
                        elif line.strip(): # Only warn if the line wasn't empty
                            print(f"Warning: Skipping malformed line (expected 2 entries): '{line.strip()}'")
                trajs.append(Trajectories(states, actions))
            except FileNotFoundError:
                print(f"Error: The file at path '{file_path}' was not found.")
            except Exception as e:
                print(f"An unexpected error occurred: {e}")

    return trajs
        
class RewardFunction(nn.Module):
    """
    R(s, a) is calculated as a linear combination of features: R(s, a) = theta * f(s, a).
    """
    def __init__(self, num_params: int, state_space: int, action_space: int):
        super().__init__()
        self.numParameters = num_params
        self.stateSpace = state_space
        self.actionSpace = action_space
        self.w = nn.Parameter(torch.rand(num_params) * 2 - 1)
        self.SAFeatures = GWFeatures(state_space, action_space, num_params)
        
        # Reward matrix is needed by the Agent for Q-value updates
        self.rewardMatrix = torch.zeros(state_space, action_space)

    def forward(self, x):
        return x @ self.w

    def generateRewardMatrix(self):
        """Generates the reward matrix R(s,a) based on current parameters (theta)."""
        with torch.no_grad(): # Reward matrix update is not part of the gradient calculation
            # R[s,a] = sum_p (theta[p] * F[s, a, p])
            self.rewardMatrix = torch.einsum('p, sap -> sa', self.w.data, self.SAFeatures.fv)
            
    def getRewardMatrix(self):
        return self.rewardMatrix


class Agent(ABC):
    """
    Abstract agent class with common functionalities 
    for Q-averaging and Q-softmax agents.
    """
    
    qValues: torch.Tensor
    qGradient: torch.Tensor
    AllTJs: List[Trajectories]
    rf: RewardFunction
    stateSpace: int
    actionSpace: int
    gamma: float
    learningRate: float
    boltzmannBeta: float
    unseenSA: set[SAPair]
    
    @abstractmethod
    def getNextQvalue(self, sprime: int) -> torch.Tensor:
        """Calculates the value of the next state V(s')."""
        pass
    
    @abstractmethod
    def updateQnQGradValues(self, threshold: float, policy_grad: torch.Tensor):
        pass
    
    def __init__(self, AllTJs: List[Trajectories], rf: RewardFunction, gamma: float, learningRate: float, boltzmannBeta: float):
        self.AllTJs = AllTJs
        self.rf = rf
        self.actionSpace = rf.actionSpace
        self.stateSpace = rf.stateSpace
        self.gamma = gamma
        self.learningRate = learningRate
        self.boltzmannBeta = boltzmannBeta
        
        self.qValues = torch.zeros(self.stateSpace, self.actionSpace)
        self.qGradient = torch.zeros(self.rf.numParameters, self.stateSpace, self.actionSpace)
        
        self.unseenSA = self.unseenStateActions()
        
    def setRf(self, rf: RewardFunction):
        """Set the reward function from externally supplied."""
        self.rf = rf

    def initQValues(self):
        """Initializing Q-values to 0.0."""
        self.qValues.fill_(0.0)

    def initQGrad(self):
        """Initializing Q-gradients to 0.0."""
        self.qGradient.fill_(0.0)
        
    def getActionProb(self, s: int, a: int) -> torch.Tensor:
        """
        Calculates the log-probability (log pi_theta(s,a)) using the log-softmax trick.
        Returns the log-probability for the given state-action pair (tensor scalar).
        """
        # Get Q-values for the current state (tensor of size [action_space])
        q_s = self.qValues[s, :]
        
        # log_softmax: log(P(a|s)) = beta * Q(s, a) - log(sum_i(exp(beta * Q(s, i))))
        log_probs = torch.log_softmax(q_s * self.boltzmannBeta, dim=-1)
        
        # Extract the log-probability for the expert action
        return log_probs[a]

    def unseenStateActions(self) -> set[SAPair]:
        """
        Returns a set of all (s,a) that are not on any trajectory, 
        plus the last step of any trajectory (to ensure its Q-value is just R(s,a)).
        """
        all_sa = {SAPair(s, a) for s in range(self.stateSpace) for a in range(self.actionSpace)}
        
        for trajectory in self.AllTJs:
            for k in range(len(trajectory.stateSequence) - 1): 
                state = trajectory.stateSequence[k].item()
                action = trajectory.actionSequence[k].item()
                all_sa.discard(SAPair(state, action)) # Remove seen (s,a) pairs

        return all_sa

    def updateUnseenQvalues(self):
        """Update Q-values for state-action pairs in unseenSA using Q(s,a) = R(s,a)."""
        with torch.no_grad():
            for sa in self.unseenSA:
                st = sa.s
                act = sa.a
                
                # Q(s,a) = Q(s,a) + alpha * ( R(s,a) - Q(s,a) )
                reward = self.rf.rewardMatrix[st, act]
                
                temporal_difference = reward - self.qValues[st, act]
                self.qValues[st, act] += self.learningRate * temporal_difference
                
    def updateUnseenQgradients(self):
        """Update Q-gradients for state-action pairs in unseenSA using grad(Q(s,a)) = f(s,a)."""
        with torch.no_grad():
            for sa in self.unseenSA:
                st = sa.s
                act = sa.a
                
                # fv is a tensor of size [num_params]
                fv = self.rf.SAFeatures.featureVector(st, act)
                
                # Q_grad[p](s,a) = Q_grad[p](s,a) + alpha * ( f_p(s,a) - Q_grad[p](s,a) )
                for p in range(self.rf.numParameters):
                    feature_p = fv[p]
                    temporal_difference_grad = feature_p - self.qGradient[p, st, act]
                    self.qGradient[p, st, act] += self.learningRate * temporal_difference_grad
                    
    def updateQvalues(self) -> float:
        """
        Update Q values using the Bellman residual for observed (s, a) pairs.
        Returns the maximum change in Q-values.
        """
        max_change = -1.0
        self.updateUnseenQvalues()
        
        with torch.no_grad():
            for trajectory in self.AllTJs:
                states = trajectory.stateSequence
                actions = trajectory.actionSequence
                
                for k in range(len(states) - 1):
                    state = states[k].item()
                    action = actions[k].item()
                    sprime = states[k+1].item()
                    
                    old_q_value = self.qValues[state, action].item()
                    reward = self.rf.rewardMatrix[state, action]
                    
                    # Q-update: Q(s,a) = Q(s,a) + alpha * ( R(s,a) + gamma * V(s') - Q(s,a) )
                    next_q_value = self.getNextQvalue(sprime).item()
                    temporal_difference = reward + self.gamma * next_q_value - old_q_value
                    new_q_value = old_q_value + self.learningRate * temporal_difference
                    self.qValues[state, action] = new_q_value
                    
                    diff = abs(old_q_value - new_q_value)
                    if diff > max_change:
                        max_change = diff

        return max_change

    def getTrajectories(self) -> List[Trajectories]:
        """Return all trajectories."""
        return self.AllTJs

# ------------------------------------------------------------------------
# Q-AVERAGING AGENT
# ------------------------------------------------------------------------

class QAveraging(Agent):
    """
    Implements the Q-Averaging agent, where the next state value V(s') is calculated 
    as the average of all Q(s', a) values.
    
    V(s') = 1/|A| * sum_a Q(s', a)
    """
    
    def __init__(self, AllTJs: List[Trajectories], rf: RewardFunction, gamma: float, learningRate: float, boltzmannBeta: float):
        super().__init__(AllTJs, rf, gamma, learningRate, boltzmannBeta)

    def getNextQvalue(self, sprime: int) -> torch.Tensor:
        """
        Calculate averaged Q-value for state sprime (V(s') = avg_a Q(s', a)).
        """
        return torch.mean(self.qValues[sprime, :])
    
    def avgQGrad(self, sprime: int, parameter: int) -> torch.Tensor:
        """
        Calculating average Q-gradient values: 1/|A| * sum_a grad_p Q(s', a).
        """
        # The Q-gradient tensor is [param, state, action].
        # We average along the action dimension for a fixed parameter and next state.
        return torch.mean(self.qGradient[parameter, sprime, :])

    def updateQnQGradValues(self, threshold: float):
        """
        Method to generate optimal Q- and QGradient-values for all state-action pairs 
        by iteratively applying the Bellman updates until convergence (or max 10000 steps).
        """
        max_q_iter = 10000

        # --- 1. Converge Q-values ---
        count = 0
        max_change = 2 * threshold
        while (count < max_q_iter) and (max_change > threshold):
            count += 1
            # self.updateQvalues() handles both seen (via trajectory) and unseen (via helper) Q-updates
            max_change = self.updateQvalues()
            
        # --- 2. Converge Q-gradients ---
        count = 0 
        max_change = 2 * threshold
        
        with torch.no_grad():
            while (count < max_q_iter) and (max_change > threshold):
                count += 1
                max_change = 0.0
                self.updateUnseenQgradients() # Update Q-grads for unseen SA pairs

                for trajectory in self.AllTJs:
                    states = trajectory.stateSequence
                    actions = trajectory.actionSequence
                    
                    for k in range(len(states) - 1):
                        state = states[k].item()
                        action = actions[k].item()
                        sprime = states[k+1].item()
                        
                        fv = self.rf.SAFeatures.featureVector(state, action)
                        
                        for p in range(self.rf.numParameters):
                            old_q_grad = self.qGradient[p, state, action].item()
                            
                            # Target gradient: f_p(s,a) + gamma * avgQGrad(s', p)
                            target_grad = fv[p] + self.gamma * self.avgQGrad(sprime, p)
                            
                            # Q_grad update: Q_grad += alpha * ( target_grad - Q_grad )
                            temporal_difference_grad = target_grad - old_q_grad
                            
                            new_q_grad = old_q_grad + self.learningRate * temporal_difference_grad
                            
                            self.qGradient[p, state, action] = new_q_grad
                            
                            diff = abs(old_q_grad - new_q_grad)
                            if diff > max_change:
                                max_change = diff


# --- MAIN INVERSE REINFORCEMENT LEARNING ---

class IRLSolver:
    def __init__(self, rf: RewardFunction, agent: Agent,
                 learning_rate: float = 0.01,
                 boltzmann_beta: float = 1.0,
                 max_likelihood_change: float = 0.001,
                 max_steps: int = 100,
                 run_id: str = "IRL_Run_01"):
        
        self.rf = rf
        self.agent = agent
        self.learningRate = learning_rate
        self.boltzmannBeta = boltzmann_beta
        self.maxLikelihoodChange = max_likelihood_change
        self.maxSteps = max_steps
        self.runID = run_id
        
        num_params = rf.numParameters
        self.num_params = num_params

        # PyTorch Optimizer for gradient ascent (using -LL as loss)
        self.optimizer = optim.SGD([self.rf.w], lr=learning_rate)
    
    def getNormalizedGradient(self, grad_vector: torch.Tensor) -> torch.Tensor:
        """
        Calculates the normalized gradient values by dividing the gradient vector
        by its L2 magnitude (Euclidean norm)
        """
        with torch.no_grad():
            # Calculate the L2 magnitude (Euclidean norm)
            gradient_magnitude = torch.linalg.norm(grad_vector)
            
            # Avoid division by zero by checking for zero magnitude
            if gradient_magnitude.item() == 0.0:
                return grad_vector 
                
            # Normalize the gradient vector
            norm_grad = grad_vector / gradient_magnitude
            
            return norm_grad
        
    def logLikelihoodOfTrajectory(self, ea: Trajectories) -> torch.Tensor:
        """
        Calculates the log-likelihood (sum of log-probabilities) of state-action 
        pairs in a single trajectory.
        """
        log_like = torch.tensor(0.0)
        
        for state, action in zip(ea.stateSequence, ea.actionSequence):
            log_prob = self.agent.getActionProb(state.item(), action.item())
            log_like = log_like + log_prob
                
        return log_like


    def logLikelihood(self) -> torch.Tensor:
        """
        Method to calculate total log-likelihood of expert's trajectories.
        """
        example_trajectories = self.agent.getTrajectories()

        sum_ll = torch.tensor(0.0)
        for trajectory in example_trajectories:
            sum_ll = sum_ll + self.logLikelihoodOfTrajectory(trajectory)
        
        return sum_ll
    
    def getLogPolicyDerivative(self, p: int, s: int, a: int) -> torch.Tensor:
        """
        Calculates the derivative of the log-policy w.r.t parameter p for a single 
        state-action pair (s, a) using quotient rule        
        """
        with torch.no_grad():
            q_s = self.agent.qValues[s, :]
            q_grad_s_p = self.agent.qGradient[p, s, :] # G_p(s, a') tensor
            beta = self.boltzmannBeta
            
            # --- 1. Common terms ---
            exp_beta_Q_all = torch.exp(beta * q_s)
            
            # N: Numerator (exp(beta * Q(s, a)))
            N = exp_beta_Q_all[a] 
            
            # Z: Denominator / Partition function (sum_i(exp(beta * Q(s, i))))
            Z = torch.sum(exp_beta_Q_all)
            
            # G_p(s, a): Q-gradient for the expert action
            G_p_expert = q_grad_s_p[a] 
            
            # --- 2. Denominator Derivative (dZ) ---
            # dZ/d_theta_p = sum_i [ exp(beta * Q(s, i)) * beta * G_p(s, i) ]
            Z_grad = torch.sum(beta * exp_beta_Q_all * q_grad_s_p)
            
            # --- 3. Numerator Derivative (dN) ---
            # dN/d_theta_p = exp(beta * Q(s, a)) * beta * G_p(s, a)
            dN_d_theta_p = N * beta * G_p_expert
            
            # --- 4. Policy Derivative Numerator ---
            # N_quotient = Z * (dN/d_theta_p) - N * (dZ/d_theta_p)
            numerator_quotient_rule = Z * dN_d_theta_p - N * Z_grad
            
            # --- 5. Policy Derivative ---
            grad_val = numerator_quotient_rule / (Z * Z)
            
            return grad_val

    def calculateAndApplyGradient(self):
        """
        Calculates the policy gradient by iterating over all expert trajectories, 
        summing the derivative of the log-policy for each expert action.
        """
        policy_gradient_vector = torch.zeros(self.num_params)

        with torch.no_grad():
            for p in range(self.num_params):
                grad_value_p = 0.0
                for trajectory in self.agent.getTrajectories():
                    for state, action in zip(trajectory.stateSequence, trajectory.actionSequence):
                        s = state.item()
                        a = action.item()
                        
                        # Calculate the derivative of pi for this single (p, s, a)
                        d_pi_d_theta_p = self.getLogPolicyDerivative(p, s, a)
                        grad_value_p += d_pi_d_theta_p.item()
                policy_gradient_vector[p] = grad_value_p

            normalized_gradient = self.getNormalizedGradient(policy_gradient_vector)
            self.rf.w.data += self.learningRate * normalized_gradient
    
    def featExpectationGradient(self):
        """
        Calculates the policy gradient (policy feature count difference) using the 
        analytically derived Q-gradients (self.agent.qGradient) and performs gradient ascent.
        
        Gradient (theta_p) = Sum_traj [ G_p(s,a) ] - Sum_states [ pi(a|s) * G_p(s,a) ]
        """
        # The accumulated gradient vector for all parameters
        policy_gradient_vector = torch.zeros(self.num_params)

        with torch.no_grad():
            
            # --- 1. Expert Feature Count (Sum of Q-Gradients along expert paths) ---
            expert_grad_sum = torch.zeros(self.num_params)
            for trajectory in self.agent.getTrajectories():
                for state, action in zip(trajectory.stateSequence, trajectory.actionSequence):
                    s = state.item()
                    a = action.item()
                    # Add the Q-gradient G_p(s,a) for the expert action
                    expert_grad_sum += self.agent.qGradient[:, s, a]
            
            # --- 2. Induced Policy Feature Count (E_pi [ Q-Gradients ]) ---
            induced_grad_sum = torch.zeros(self.num_params)
            
            for s in range(self.rf.stateSpace):
                # Calculate policy pi(a|s) = softmax(beta * Q(s, a))
                q_s = self.agent.qValues[s, :]
                probs = torch.softmax(q_s * self.boltzmannBeta, dim=-1) # pi(a|s)
                
                # Induced count = sum_a [ pi(a|s) * G_p(s, a) ]
                # qGradient is [P, S, A]. We need [P, A] for state s.
                q_grad_s = self.agent.qGradient[:, s, :]
                
                # E_pi [ G_p(s,a) ] = Sum_a [ pi(a|s) * G_p(s, a) ]
                induced_grad_sum += torch.einsum('a, pa -> p', probs, q_grad_s)


            # --- 3. Final Gradient and Parameter Update ---
            
            # Policy Gradient = Expert Count - Induced Count
            policy_gradient_vector = self.boltzmannBeta * (expert_grad_sum - induced_grad_sum)
            normalized_gradient = self.getNormalizedGradient(policy_gradient_vector)
            
            # Perform manual SGD step: theta = theta + learning_rate * grad
            self.rf.w.data += self.learningRate * normalized_gradient
    
    def performIRL(self):
        """
        The main loop for Inverse Reinforcement Learning (IRL) using 
        SGD for gradient ascent.
        """
        
        precision = ".4f"
        L = -float('inf') 
        L_prime = torch.tensor(0.0)
        L_prime_value = L_prime.item()
        delta = float('inf') 
        
        self.rf.generateRewardMatrix()
        self.agent.initQValues()
        self.agent.initQGrad()
        
        count = 0
        
        while delta > self.maxLikelihoodChange and count < self.maxSteps:
            
            L = L_prime_value
            
            # 1. Update reward function (R depends on the current theta)
            self.rf.generateRewardMatrix()
            self.agent.setRf(self.rf)
            
            # 2. Update Q-values and Q-gradients
            # This step finds the optimal policy for the current theta and the gradient of Q w.r.t theta.
            self.agent.updateQnQGradValues(self.maxLikelihoodChange)
            
            # 3. Calculate total log-likelihood
            L_prime_value = self.logLikelihood().item()
            
            # 4. Calculate and apply the analytic policy gradient
            self.calculateAndApplyGradient()
            
            # 5. Calculate delta (stopping condition)
            delta = abs(L - L_prime_value)
            
            # Print initial status
            if count % 200 == 0:
                params_str = ",".join(f"{p.item():{precision}}" for p in self.rf.w.data)
                out_str = f"{self.runID} step {count}: {params_str}, LL={L_prime_value:{precision}}"
                print(out_str)
                
            count += 1
        
        # --- Final Printout ---
        final_ll = self.logLikelihood().item()
        params_str = ",".join(f"{p.item():{precision}}" for p in self.rf.w.data)
        out_str = f"{self.runID} final: {params_str}, {count} iterations, LL={final_ll:{precision}}"
        print(out_str)
        return [p.item() for p in self.rf.w.data], final_ll

if __name__ == '__main__':
    # 1. Define problem size
    NUM_PARAMS = 5
    NUM_STATES = 25
    ACTION_SPACE = 4
    GAMMA = 0.99
    LR = 0.1
    BETA = 0.01
    
    # 2. Sample expert data
    # expert_data = [
    #     Trajectories(states=[6, 5, 0], actions=[0, 3, 2]),
    #     Trajectories(states=[22, 23, 24], actions=[2, 2, 3]),
    #     Trajectories(states=[17, 16, 15, 20], actions=[0, 0, 1, 0]),
    #     Trajectories(states=[16, 15, 20], actions=[0, 1, 0]),
    #     Trajectories(states=[23, 24], actions=[2, 3]),
    #     Trajectories(states=[9, 4], actions=[3, 1]),
    #     Trajectories(states=[2, 3, 4], actions=[2, 2, 1]),
    #     Trajectories(states=[19, 24], actions=[1, 3]),
    #     Trajectories(states=[12, 17, 16, 15, 20], actions=[1, 0, 0, 1, 0]),
    #     Trajectories(states=[15, 20], actions=[1, 0]),
    #     Trajectories(states=[3, 4], actions=[2, 1]),
    #     Trajectories(states=[5, 0], actions=[3, 2])
    # ]
    expert_data = read_state_actions("data/gridworld/")

    ws = []
    lls = []
    
    for run in range(15):
        # 3. Initialize reward function
        rf_instance = RewardFunction(NUM_PARAMS, NUM_STATES, ACTION_SPACE)
        
        # 4. Initialize the QAveraging agent
        agent_instance = QAveraging(
            AllTJs=expert_data, 
            rf=rf_instance, 
            gamma=GAMMA, 
            learningRate=LR, 
            boltzmannBeta=BETA
        )
        
        # 5. Initialize the solver
        solver = IRLSolver(
            rf=rf_instance, 
            agent=agent_instance,
            learning_rate=LR, 
            boltzmann_beta=BETA, 
            max_likelihood_change=1e-4,
            max_steps=20000,
            run_id="IRL_QAveraging"
        )
        
        print(f"Starting MLE run {run}...")
        w, ll = solver.performIRL()
        ws.append(w)
        lls.append(ll)
        print(f"\nMLE run {run} finished.")
    ws = np.array(ws)
    print(np.mean(ws, axis=0), np.std(ws, axis=0))
    lls = np.array(lls)
    print(np.mean(lls), np.std(lls))