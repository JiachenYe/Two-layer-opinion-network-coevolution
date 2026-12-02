# =============================================================================
# Two-layer opinion-network co-evolution model
# This script generates simulation trajectories and derived network/opinion metrics.
# =============================================================================
# Standard-library modules
import os
import time
import pickle

# Third-party scientific-computing, network-analysis, and plotting libraries
import numpy as np
import networkx as nx




# Randomly permute node labels to avoid systematic alignment of structural positions
# when the online and offline network layers are generated independently.
def shuffle_netwoprk_node_labels(G):
    N = G.number_of_nodes()
    nodes = list(G.nodes())
    nodes_shuffled = nodes.copy()
    np.random.shuffle(nodes_shuffled)
    mapping = {old:new for old,new in zip(nodes,nodes_shuffled)}
    G_shuffled = nx.Graph()
    G_shuffled.add_nodes_from(range(N))
    G_shuffled.add_edges_from([(mapping[u],mapping[v]) for u,v in G.edges()])
    return G_shuffled

# Generate the online scale-free (SF) layer using the Barabasi-Albert model
# and the offline small-world (SW) layer using the Watts-Strogatz model.
def generate_two_layer_network(N, k=8, p=0.15, m=4):
    G_on = nx.barabasi_albert_graph(N, m)
    G_on = shuffle_netwoprk_node_labels(G_on)
    G_off = nx.watts_strogatz_graph(N, k, p)
    G_off = shuffle_netwoprk_node_labels(G_off)
    return G_on, G_off


# Select fixed-opinion seed nodes. The default strategy selects high-degree nodes;
# the selected seeds are then divided into positive and negative groups.
def generate_seeds(G,r,mode='degree'):
    N = len(G.nodes())
    ns = round(N*r)
    if mode == 'random':
        seeds = np.random.choice(N,ns,replace=False)
    elif mode == 'degree':
        seeds = [node for node, deg in sorted(G.degree, key=lambda x: x[1], reverse=True)][0:ns]
        np.random.shuffle(seeds)
    seeds_pos = seeds[0:round(ns/2)]
    seeds_neg = seeds[round(ns/2):ns]
    return seeds_pos,seeds_neg


# Construct normalized neighbor weights. The default degree-based scheme assigns
# weights in proportion to neighbors' degrees; uniform weighting is also supported.
def generate_weights(G,mode='degree'):
    N = len(G.nodes())
    Neighbors = [list(G.neighbors(i)) for i in range(N)]
    Degrees = list(dict(G.degree).values())
    Weights = []
    for i in range(N):
        neighbors = Neighbors[i]
        if mode == 'degree':
            degrees = [Degrees[nb] for nb in neighbors]
            weights = [d/sum(degrees) for d in degrees]
        elif mode == 'uniform':
            if len(neighbors)>0:
                weights = [1/len(neighbors)]*len(neighbors)
            else:
                weights = []
        Weights.append(weights)
    return Neighbors,Weights


# Apply opinion-dependent irreversible edge removal to one network layer.
# An edge is eligible only when its endpoints have opposite, non-neutral opinions
# and their opinion difference exceeds the divergence threshold; p controls removal.
def adaptive_disconnect(G,state,th,p,eps):
    G_new = G.copy()
    edges = np.array(G_new.edges())
    S_i = state[edges[:,0]]
    S_j = state[edges[:,1]]
    cond1 = np.abs(S_i - S_j)>th
    cond2 = S_i*S_j<0
    cond3 = (np.abs(S_i) > eps) & (np.abs(S_j) > eps)
    cond4 = np.random.random(len(edges)) < p
    cond = cond1 & cond2 & cond3 & cond4
    edges_to_remove = edges[cond]
    if len(edges_to_remove) > 0:
        G_new.remove_edges_from(edges_to_remove)
    return G_new

# Check whether at least one edge satisfies the opinion-based disconnection criteria.
# This check is used by the optional early-stopping condition.
def has_disconnectable_edges(G,state,th,eps):
    edges = np.array(list(G.edges()))
    S_i = state[edges[:,0]]
    S_j = state[edges[:,1]]
    cond1 = np.abs(S_i - S_j)>th
    cond2 = S_i*S_j<0
    cond3 = (np.abs(S_i) > eps) & (np.abs(S_j) > eps)
    cond = cond1 & cond2 & cond3
    return np.any(cond)

# Calculate structural time series for a sequence of network snapshots:
# CDC is cumulative edge removal normalized by the initial edge count, and
# LCC is the largest connected-component size normalized by the node count.
def extract_network_info(G_series):
    N = G_series[0].number_of_nodes()
    T = len(G_series)
    E = [G.number_of_edges() for G in G_series]
    Component_Size = [[len(c) for c in nx.connected_components(G)] for G in G_series]
    CDC = np.hstack((0,np.cumsum(-np.diff(E))))/E[0]
    LCC = np.array([max(cs) for cs in Component_Size])/N
    return CDC,LCC

    
# Simulate opinion updates and opinion-dependent disconnection in the two layers.
# lambda (lam) controls the relative layer contributions; eta is the opinion-adjustment
# rate; th and eps define edge-disconnection eligibility; p_on and p_off are layer-specific
# disconnection probabilities. When enabled, early stopping requires both opinion
# stabilization and the absence of any remaining eligible edges in either layer.
def opinion_war(N,T,G_on,G_off,seeds_pos,seeds_neg,
                lam=0.5,th=0.5,p_on=1,p_off=1,eps=0.1,eta=0.5,tol=1e-6,
                weight_mode='degree',early_stop=False):

    G_adapt_on = G_on.copy()
    G_adapt_off = G_off.copy()

    G_series_on = [G_on]
    G_series_off = [G_off]

    States = np.zeros((N,T+1))
    States[seeds_pos,:] = 1
    States[seeds_neg,:] = -1

    Pressure = np.zeros([2,N,T+1])

        # Update all non-seed opinions synchronously using the opinions at time t.
    for t in range(T):

        states = States[:,t]

        # Recompute neighbor sets and normalized weights from the current network snapshots.
        Neighbors_on,Weights_on = generate_weights(G_adapt_on,mode=weight_mode)
        Neighbors_off,Weights_off = generate_weights(G_adapt_off,mode=weight_mode)

        for i in range(N):

            if i in seeds_pos or i in seeds_neg:
                continue

            nb_on = Neighbors_on[i]
            w_on = Weights_on[i]
            # Calculate the weighted social influence from the online SF layer.
            pressure_on = (1-lam)*sum([w_on[k]*states[nb_on[k]] for k in range(len(nb_on))])
            Pressure[0,i,t+1] = pressure_on

            nb_off = Neighbors_off[i]
            w_off = Weights_off[i]
            # Calculate the weighted social influence from the offline SW layer.
            pressure_off = lam*sum([w_off[k]*states[nb_off[k]] for k in range(len(nb_off))])
            Pressure[1,i,t+1] = pressure_off

            # Apply additive social influence and constrain opinions to [-1, 1].
            pressure = eta*(pressure_off+pressure_on)
            States[i,t+1] = np.clip(states[i]+pressure,-1,1)

        # Use the newly updated opinion vector to determine eligible edge removals.
        states_new = States[:,t+1]

        # After the opinion update, apply disconnection separately to both layers.
        G_adapt_on = adaptive_disconnect(G_adapt_on,states_new,th,p_on,eps)
        G_adapt_off = adaptive_disconnect(G_adapt_off,states_new,th,p_off,eps)

        G_series_on.append(G_adapt_on)
        G_series_off.append(G_adapt_off)

            # Stop only when opinions have stabilized and neither layer has eligible edges.
        if early_stop:
            # Measure the change in the full opinion vector between consecutive time steps.
            state_diff = np.linalg.norm(States[:,t+1]-States[:,t])
            active_on = has_disconnectable_edges(G_adapt_on,states_new,th,eps)
            active_off = has_disconnectable_edges(G_adapt_off,states_new,th,eps)
            if state_diff<tol and not active_on and not active_off:
                break

    T_actual = t+1
    States = States[:,0:T_actual+1]
    Pressure = Pressure[:,:,0:T_actual+1]

    return States,G_series_on,G_series_off,Pressure

# Calculate the camp imbalance for the final state.
def calculate_CampImba(state,eps=0.1):
    N_pos = np.sum(state>eps)
    N_neg = np.sum(state<-eps)
    f = N_pos/(N_pos+N_neg)
    B = np.abs(2*f-1)
    return B

# Calculate the layer contribution ratio for nodes incident to edges removed at each step.
# Observations with zero total pressure are omitted because the ratio is undefined.
def calculate_LCR(G_series,Pressure):
    LCR = []
    for t in range(len(G_series)-1):
        G0 = G_series[t]
        G1 = G_series[t+1]
        # Identify edges removed between two consecutive network snapshots.
        edges_removed = list(G0.edges()-G1.edges())
        nodes = {node for edge in edges_removed for node in edge}
        for i in nodes:
            # Compare the absolute layer-specific pressure contributions for this node.
            pre_on = abs(Pressure[0,i,t+1])
            pre_off = abs(Pressure[1,i,t+1])
            if pre_on+pre_off>0:
                LCR.append(pre_on/(pre_on+pre_off))
    return LCR

# Calculate each node's maximum cross-pressure intensity over time in a single layer.
# The index measures the balance between positive and negative non-neutral neighbors.
def calculate_CPI_1L(States,G_series,eps=0.1):
    N,T = States.shape
    CPI = []
    for i in range(N):
        cpi = []
        for t in range(1,T):
            # Use the neighbors present in the network at the corresponding time step.
            neighbors = list(G_series[t].neighbors(i))
            state = States[neighbors,t]
            n_plus = np.sum(state > eps)
            n_minus = np.sum(state < -eps)
            denom = n_plus + n_minus
            if denom>0:
                cpi.append(min([n_plus,n_minus])*2/denom)
        if len(cpi)>0:
            CPI.append(max(cpi))
    return(CPI)

# Calculate maximum cross-pressure intensity in the two-layer system.
# The union of the two neighbor sets is used so that shared neighbors are counted once.
def calculate_CPI_2L(States,G_series_on,G_series_off,eps=0.1):
    N,T = States.shape
    CPI = []
    for i in range(N):
        cpi = []
        for t in range(1,T):
            neighbors_on = list(G_series_on[t].neighbors(i))
            neighbors_off = list(G_series_off[t].neighbors(i))
            # Merge the two layer-specific neighbor sets and remove duplicate node IDs.
            neighbors = list(set(neighbors_on+neighbors_off))
            state = States[neighbors,t]
            n_plus = np.sum(state > eps)
            n_minus = np.sum(state < -eps)
            denom = n_plus + n_minus
            if denom>0:
                cpi.append(min([n_plus,n_minus])*2/denom)
        if len(cpi)>0:
            CPI.append(max(cpi))
    return(CPI)

# Calculate the ratio of the first time a node reaches its final opinion in the
# two-layer system to the corresponding time in a single-layer system.
# Nodes whose single-layer reference time is zero are excluded.
def calculate_CTR(States_1L,States_2L):
    N = States_1L.shape[0]
    CTR = []
    for i in range(N):
        tau_1L = np.where(States_1L[i,:]==States_1L[i,-1])[0][0]
        tau_2L = np.where(States_2L[i,:]==States_2L[i,-1])[0][0]
        if tau_1L>0:
            CTR.append(tau_2L/tau_1L)
    return CTR
        



##########################################################################

# Main execution: generate the baseline data, probability-scan data, and the
# r = 0.012 sensitivity dataset defined in this source file.
if __name__ == "__main__":

    # Number of independent simulation realizations.
    C = 100
    

    # Baseline experiment: N = 500 nodes, T = 50 time steps, and seed fraction r = 0.02.
    # Each realization uses one generated pair of layer topologies and one seed set
    # for the SF-only (lam=0), SW-only (lam=1), and equally weighted two-layer (lam=0.5) cases.
    ### Data for baseline setting #######################################################################
    
    folder_name = 'data_baseline'
    if not os.path.exists(folder_name):
        os.makedirs(folder_name)

    N = 500
    T = 50
    r = 0.02
    
    start = time.time()

    for c in range(C):

        # Generate a fresh pair of network layers and select the seed nodes for this realization.
        G_on, G_off = generate_two_layer_network(N)
        seeds_pos,seeds_neg = generate_seeds(G_on,r)

        States,G_series_on,G_series_off,_ = opinion_war(N,T,G_on,G_off,seeds_pos,seeds_neg,lam=0)
        np.save(folder_name+'/States_SF_{}.npy'.format(c),States)
        with open(folder_name+'/G_series_SF_{}.pkl'.format(c), 'wb') as f:
            pickle.dump(G_series_on, f)

        States,G_series_on,G_series_off,_ = opinion_war(N,T,G_on,G_off,seeds_pos,seeds_neg,lam=1)
        np.save(folder_name+'/States_WS_{}.npy'.format(c),States)
        with open(folder_name+'/G_series_WS_{}.pkl'.format(c), 'wb') as f:
            pickle.dump(G_series_off, f)

        States,G_series_on,G_series_off,Pressure = opinion_war(N,T,G_on,G_off,seeds_pos,seeds_neg,lam=0.5)
        np.save(folder_name+'/States_DB_{}.npy'.format(c),States)
        np.save(folder_name+'/Pressure_DB_{}.npy'.format(c),Pressure)
        with open(folder_name+'/G_series_DB_on_{}.pkl'.format(c), 'wb') as f:
            pickle.dump(G_series_on, f)
        with open(folder_name+'/G_series_DB_off_{}.pkl'.format(c), 'wb') as f:
            pickle.dump(G_series_off, f)

        end = time.time()
        spends = (end-start)/60
        
        print('round:{}; time:{:.2f}'.format(c+1,spends))
    
    # Allocate arrays for realization-level structural, opinion, and node-level indicators.
    LCC_SF = np.zeros([C,T+1])
    LCC_WS = np.zeros([C,T+1])
    LCC_on = np.zeros([C,T+1])
    LCC_off = np.zeros([C,T+1])

    CDC_SF = np.zeros([C,T+1])
    CDC_WS = np.zeros([C,T+1])
    CDC_on = np.zeros([C,T+1])
    CDC_off = np.zeros([C,T+1])

    Polar_SF = np.zeros([C,T+1])
    Polar_WS = np.zeros([C,T+1])
    Polar_DB = np.zeros([C,T+1])

    
    N_components_SF = np.zeros(C)
    N_components_WS = np.zeros(C)
    N_components_on = np.zeros(C)
    N_components_off = np.zeros(C)

    Size_components_on = []
    Size_components_off = []

    StateFinal_SF = np.zeros([C,N])
    StateFinal_WS = np.zeros([C,N])
    StateFinal_DB = np.zeros([C,N])

    CampImba_SF = np.zeros(C)
    CampImba_WS = np.zeros(C)
    CampImba_DB = np.zeros(C)

    LCR_on = []
    LCR_off = []

    CPI_SF = []
    CPI_WS = []
    CPI_DB = []

    CTR_on = []
    CTR_off = []
    

    for c in range(C):

        print(c+1)

        States_SF = np.load(folder_name+'/States_SF_{}.npy'.format(c))
        States_WS = np.load(folder_name+'/States_WS_{}.npy'.format(c))
        States_DB = np.load(folder_name+'/States_DB_{}.npy'.format(c))
        
        Pressure = np.load(folder_name+'/Pressure_DB_{}.npy'.format(c))


        with open(folder_name+'/G_series_SF_{}.pkl'.format(c), 'rb') as f:
            G_series_SF = pickle.load(f)

        with open(folder_name+'/G_series_WS_{}.pkl'.format(c), 'rb') as f:
            G_series_WS = pickle.load(f)

        with open(folder_name+'/G_series_DB_on_{}.pkl'.format(c), 'rb') as f:
            G_series_on = pickle.load(f)

        with open(folder_name+'/G_series_DB_off_{}.pkl'.format(c), 'rb') as f:
            G_series_off = pickle.load(f)

        ############################################

        # Structural indicators: cumulative disconnections (CDC) and largest component (LCC).
        cdc_SF,lcc_SF = extract_network_info(G_series_SF)
        CDC_SF[c,:] = cdc_SF; LCC_SF[c,:] = lcc_SF

        cdc_WS,lcc_WS = extract_network_info(G_series_WS)
        CDC_WS[c,:] = cdc_WS; LCC_WS[c,:] = lcc_WS

        cdc_on,lcc_on = extract_network_info(G_series_on)
        CDC_on[c,:] = cdc_on; LCC_on[c,:] = lcc_on

        cdc_off,lcc_off = extract_network_info(G_series_off)
        CDC_off[c,:] = cdc_off; LCC_off[c,:] = lcc_off

        ############################################
       
        # Opinion polarization is calculated as the variance of node opinions at each time step.
        Polar_SF[c,:] = [np.var(States_SF[:,t]) for t in range(T+1)]
        Polar_WS[c,:] = [np.var(States_WS[:,t]) for t in range(T+1)]
        Polar_DB[c,:] = [np.var(States_DB[:,t]) for t in range(T+1)]

        
        ############################################
    
        # Count connected components in the final network snapshots.
        N_components_SF[c] = nx.number_connected_components(G_series_SF[-1])
        N_components_WS[c] = nx.number_connected_components(G_series_WS[-1])
        N_components_on[c] = nx.number_connected_components(G_series_on[-1])
        N_components_off[c] = nx.number_connected_components(G_series_off[-1])

        ############################################

        # Collect component sizes after excluding the two largest components.
        Size_components_on += sorted([len(c) for c in nx.connected_components(G_series_on[-1])])[:-2]
        Size_components_off += sorted([len(c) for c in nx.connected_components(G_series_off[-1])])[:-2]

        ############################################

        # Store the final opinion of every node in each realization.
        StateFinal_SF[c,:] = States_SF[:,-1]
        StateFinal_WS[c,:] = States_WS[:,-1]
        StateFinal_DB[c,:] = States_DB[:,-1]

        ############################################

        # Aggregate event-based layer contribution ratios for the two-layer realization.
        LCR_on += calculate_LCR(G_series_on,Pressure)
        LCR_off += calculate_LCR(G_series_off,Pressure)

        ############################################
        
        # Store the camp imbalance of the final state in each realization.
        CampImba_SF[c] = calculate_CampImba(States_SF[:,-1])
        CampImba_WS[c] = calculate_CampImba(States_WS[:,-1])
        CampImba_DB[c] = calculate_CampImba(States_DB[:,-1])

        ############################################

        # Aggregate each node's maximum cross-pressure intensity for each model condition.
        CPI_SF += calculate_CPI_1L(States_SF,G_series_SF)
        CPI_WS += calculate_CPI_1L(States_WS,G_series_WS)
        CPI_DB += calculate_CPI_2L(States_DB,G_series_on,G_series_off)

        ############################################

        # Compare node-level convergence times between the two-layer and single-layer systems.
        CTR_on += calculate_CTR(States_SF,States_DB)
        CTR_off += calculate_CTR(States_WS,States_DB)
        
    
    # Save the aggregated baseline indicators for subsequent analysis and figure generation.
    # Save final structural and polarization indicators for the r = 0.012 sensitivity run.
    np.save(folder_name+'/LCC_SF.npy',LCC_SF)
    np.save(folder_name+'/LCC_WS.npy',LCC_WS)
    np.save(folder_name+'/LCC_on.npy',LCC_on)
    np.save(folder_name+'/LCC_off.npy',LCC_off)

    np.save(folder_name+'/CDC_SF.npy',CDC_SF)
    np.save(folder_name+'/CDC_WS.npy',CDC_WS)
    np.save(folder_name+'/CDC_on.npy',CDC_on)
    np.save(folder_name+'/CDC_off.npy',CDC_off)

    np.save(folder_name+'/Polar_SF.npy',Polar_SF)
    np.save(folder_name+'/Polar_WS.npy',Polar_WS)
    np.save(folder_name+'/Polar_DB.npy',Polar_DB)
    
    np.save(folder_name+'/N_components_SF.npy',N_components_SF)
    np.save(folder_name+'/N_components_WS.npy',N_components_WS)
    np.save(folder_name+'/N_components_on.npy',N_components_on)
    np.save(folder_name+'/N_components_off.npy',N_components_off)

    np.save(folder_name+'/Size_components_on.npy',Size_components_on)
    np.save(folder_name+'/Size_components_off.npy',Size_components_off)

    np.save(folder_name+'/StateFinal_SF.npy',StateFinal_SF)
    np.save(folder_name+'/StateFinal_WS.npy',StateFinal_WS)
    np.save(folder_name+'/StateFinal_DB.npy',StateFinal_DB)

    np.save(folder_name+'/CampImba_SF.npy',CampImba_SF)
    np.save(folder_name+'/CampImba_WS.npy',CampImba_WS)
    np.save(folder_name+'/CampImba_DB.npy',CampImba_DB)
    
    np.save(folder_name+'/LCR_on.npy',LCR_on)
    np.save(folder_name+'/LCR_off.npy',LCR_off)

    np.save(folder_name+'/CPI_SF.npy',CPI_SF)
    np.save(folder_name+'/CPI_WS.npy',CPI_WS)
    np.save(folder_name+'/CPI_DB.npy',CPI_DB)

    np.save(folder_name+'/CTR_on.npy',CTR_on)
    np.save(folder_name+'/CTR_off.npy',CTR_off)
    



    # Probability scan: evaluate combinations of p_on and p_off for each realization.
    # Within a realization, the same generated layer pair and seed set are used across combinations.
    ### Data for the scan of p ##########################################################################

    
    folder_name = 'data_pscan'
    if not os.path.exists(folder_name):
        os.makedirs(folder_name)

    N = 500
    T = 500
    r = 0.02

    # 50-by-50 probability-scan arrays.
    P_on = np.linspace(0.02,1,2)
    P_off = np.linspace(0.02,1,2)

    start = time.time()

    for c in range(C):

        G_on, G_off = generate_two_layer_network(N)
        seeds_pos,seeds_neg = generate_seeds(G_on,r)

        Polar = np.zeros([len(P_on),len(P_off)])
        LCC_on = np.zeros([len(P_on),len(P_off)])
        LCC_off = np.zeros([len(P_on),len(P_off)])
        Steps = np.zeros([len(P_on),len(P_off)])

        for u in range(len(P_on)):

            for v in range(len(P_off)):

                p_on = P_on[u]
                p_off = P_off[v]

                # Early stopping is enabled; the retained trajectory length is recorded below.
                States,G_series_on,G_series_off,_ = opinion_war(N,T,G_on,G_off,seeds_pos,seeds_neg,
                                                                p_on=p_on,p_off=p_off,early_stop=True)

                polar = np.var(States[:,-1])
                Polar[u,v] = polar

                _,lcc = extract_network_info(G_series_on)
                LCC_on[u,v] = lcc[-1]

                _,lcc = extract_network_info(G_series_off)
                LCC_off[u,v] = lcc[-1]

                # Record the number of stored time points for this probability combination.
                Steps[u,v] = States.shape[1]

                end = time.time()
                spends = (end-start)/60
                print('round:{}; p_on:{:.2f}; p_off:{:.2f}; time:{:.2f}'.format(c+1,p_on,p_off,spends))

        # Save the realization-level probability-scan metrics and convergence-step counts.
        np.save('data_pscan/Polar_{}.npy'.format(c),Polar)
        np.save('data_pscan/LCC_on_{}.npy'.format(c),LCC_on)
        np.save('data_pscan/LCC_off_{}.npy'.format(c),LCC_off)
        np.save('data_pscan/Steps_{}.npy'.format(c),Steps)
    



    # Additional sensitivity with various model parameters, taking the seed fraction as an example
    # This block compares the SF-only, SW-only, and two-layer conditions for each realization.
    ### Data for sensitivity analyses ###################################################################

    folder_name = 'data_r0.012'
    if not os.path.exists(folder_name):
        os.makedirs(folder_name)

    N = 500
    T = 1000
    # Seed fraction for this additional sensitivity-analysis dataset.
    r = 0.012

    LCC_SF = np.zeros(C)
    LCC_WS = np.zeros(C)
    LCC_on = np.zeros(C)
    LCC_off = np.zeros(C)

    CDC_SF = np.zeros(C)
    CDC_WS = np.zeros(C)
    CDC_on = np.zeros(C)
    CDC_off = np.zeros(C)

    Polar_SF = np.zeros(C)
    Polar_WS = np.zeros(C)
    Polar_DB = np.zeros(C)


    start = time.time()

    for c in range(C):

        G_on, G_off = generate_two_layer_network(N)
        seeds_pos,seeds_neg = generate_seeds(G_on,r)

        ############################################

        States,G_series_on,G_series_off,_ = opinion_war(N,T,G_on,G_off,seeds_pos,seeds_neg,
                                                        lam=0,early_stop=True)
        
        np.save(folder_name+'/States_SF_{}.npy'.format(c),States)
        with open(folder_name+'/G_series_SF_{}.pkl'.format(c), 'wb') as f:
            pickle.dump(G_series_on, f)
        
        cdc_SF,lcc_SF = extract_network_info(G_series_on)
        CDC_SF[c] = cdc_SF[-1]; LCC_SF[c] = lcc_SF[-1]
        Polar_SF[c] = np.var(States[:,-1])
         
        ############################################

        States,G_series_on,G_series_off,_ = opinion_war(N,T,G_on,G_off,seeds_pos,seeds_neg,
                                                        lam=1,early_stop=True)
        
        np.save(folder_name+'/States_WS_{}.npy'.format(c),States)
        with open(folder_name+'/G_series_WS_{}.pkl'.format(c), 'wb') as f:
            pickle.dump(G_series_off, f)

        cdc_WS,lcc_WS = extract_network_info(G_series_off)
        CDC_WS[c] = cdc_WS[-1]; LCC_WS[c] = lcc_WS[-1]
        Polar_WS[c] = np.var(States[:,-1])

        ############################################

        States,G_series_on,G_series_off,_ = opinion_war(N,T,G_on,G_off,seeds_pos,seeds_neg,
                                                        lam=0.5,early_stop=True)
        
        np.save(folder_name+'/States_DB_{}.npy'.format(c),States)
        with open(folder_name+'/G_series_DB_on_{}.pkl'.format(c), 'wb') as f:
            pickle.dump(G_series_on, f)
        with open(folder_name+'/G_series_DB_off_{}.pkl'.format(c), 'wb') as f:
            pickle.dump(G_series_off, f)

        cdc_on,lcc_on = extract_network_info(G_series_on)
        CDC_on[c] = cdc_on[-1]; LCC_on[c] = lcc_on[-1]
        cdc_off,lcc_off = extract_network_info(G_series_off)
        CDC_off[c] = cdc_off[-1]; LCC_off[c] = lcc_off[-1]
        Polar_DB[c] = np.var(States[:,-1])

        ############################################

        end = time.time()
        spends = (end-start)/60
        
        print('round:{}; time:{:.2f}'.format(c+1,spends))
    

    np.save(folder_name+'/LCC_SF.npy',LCC_SF)
    np.save(folder_name+'/LCC_WS.npy',LCC_WS)
    np.save(folder_name+'/LCC_on.npy',LCC_on)
    np.save(folder_name+'/LCC_off.npy',LCC_off)

    np.save(folder_name+'/CDC_SF.npy',CDC_SF)
    np.save(folder_name+'/CDC_WS.npy',CDC_WS)
    np.save(folder_name+'/CDC_on.npy',CDC_on)
    np.save(folder_name+'/CDC_off.npy',CDC_off)

    np.save(folder_name+'/Polar_SF.npy',Polar_SF)
    np.save(folder_name+'/Polar_WS.npy',Polar_WS)
    np.save(folder_name+'/Polar_DB.npy',Polar_DB)

    