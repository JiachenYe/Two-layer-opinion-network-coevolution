# =============================================================================
# Figure-generation script for the two-layer opinion-network co-evolution study
# This script reads precomputed simulation outputs and saves the manuscript figures.
# =============================================================================
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import bootstrap


# Calculate the sample mean and 95% BCa bootstrap confidence interval
# using 10,000 resamples.
def mean_ci(data):
    data = np.asarray(data,dtype=float)
    res = bootstrap((data,),np.mean,confidence_level=0.95,
                    n_resamples=10000,method='BCa',
                    rng = np.random.default_rng(42))
    mean = np.mean(data)
    low = res.confidence_interval.low
    high = res.confidence_interval.high
    return mean,low,high



# Run all figure-generation blocks. Required data folders must exist in the
# current working directory before this script is executed.
if __name__ == "__main__":

    # Number of independent realizations expected in the baseline and robustness datasets.
    C = 100
    
    color_SF = "#EA4A3B"
    color_WS = "#074B7C"
    color_on = "#F4C347"
    color_off = "#1DBACC"
    color_DB = "#62B342"

    
    # Figure 2: structural evolution, realization-level LCC trajectories,
    # and distributions of the final numbers of connected components.
    # Input data are loaded from data_baseline/.
    ### Figure 2 ########################################################################################
    
    T = 50
    folder_name = 'data_baseline'

    LCC_SF = np.load(folder_name+'/LCC_SF.npy')
    LCC_WS = np.load(folder_name+'/LCC_WS.npy')
    LCC_on = np.load(folder_name+'/LCC_on.npy')
    LCC_off = np.load(folder_name+'/LCC_off.npy')

    CDC_SF = np.load(folder_name+'/CDC_SF.npy')
    CDC_WS = np.load(folder_name+'/CDC_WS.npy')
    CDC_on = np.load(folder_name+'/CDC_on.npy')
    CDC_off = np.load(folder_name+'/CDC_off.npy')

    N_components_SF = np.load(folder_name+'/N_components_SF.npy')
    N_components_WS = np.load(folder_name+'/N_components_WS.npy')
    N_components_on = np.load(folder_name+'/N_components_on.npy')
    N_components_off = np.load(folder_name+'/N_components_off.npy')
    
    fig, axes = plt.subplots(2,3, figsize=(22, 10))

    ax1 = axes[0,0]
    ax2 = ax1.twinx()
    ax1.plot(range(T+1),LCC_WS.mean(axis=0),color=color_WS,linewidth=3,label='SW-1L,LCC')
    ax1.plot(range(T+1),LCC_off.mean(axis=0),color=color_off,linewidth=3,label='SW-2L,LCC')
    ax1.set_xlabel('Time step',fontsize=26)
    ax1.set_ylabel('LCC',fontsize=26)
    ax1.tick_params(axis='both',labelsize=24)
    lines1,labels1 = ax1.get_legend_handles_labels()
    ax2.plot(range(T+1),CDC_WS.mean(axis=0),marker='d',linestyle='none',markerfacecolor='none',markeredgecolor=color_WS,markeredgewidth=2,label='SW-1L,CD')
    ax2.plot(range(T+1),CDC_off.mean(axis=0),marker='d',linestyle='none',markerfacecolor='none',markeredgecolor=color_off,markeredgewidth=2,label='SW-2L,CD')
    ax2.set_ylabel('Cumu. disconnections',fontsize=26)
    ax2.tick_params(axis='both',labelsize=24)
    lines2,labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines1+lines2,labels1+labels2,fontsize=22,loc='upper right',bbox_to_anchor=(1.0,0.97))

    ax1 = axes[1,0]
    ax2 = ax1.twinx()
    ax1.plot(range(T+1),LCC_SF.mean(axis=0),color=color_SF,linewidth=3,label='SF-1L,LCC')
    ax1.plot(range(T+1),LCC_on.mean(axis=0),color=color_on,linewidth=3,label='SF-2L,LCC')
    ax1.set_xlabel('Time step',fontsize=26)
    ax1.set_ylabel('LCC',fontsize=26)
    ax1.tick_params(axis='both',labelsize=24)
    lines1,labels1 = ax1.get_legend_handles_labels()
    ax2.plot(range(T+1),CDC_SF.mean(axis=0),marker='d',linestyle='none',markerfacecolor='none',markeredgecolor=color_SF,markeredgewidth=2,label='SF-1L,CD')
    ax2.plot(range(T+1),CDC_on.mean(axis=0),marker='d',linestyle='none',markerfacecolor='none',markeredgecolor=color_on,markeredgewidth=2,label='SF-2L,CD')
    ax2.set_ylabel('Cumu. disconnections',fontsize=26)
    ax2.tick_params(axis='both',labelsize=24)
    lines2,labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines1+lines2,labels1+labels2,fontsize=22,loc='upper right',bbox_to_anchor=(1.0,0.92))

    ax = axes[0,1]
    for c in range(C):
        ax.plot(LCC_WS[c,:],color=color_WS,alpha=0.7,label='SW-1L')
        ax.plot(LCC_off[c,:],color=color_off,alpha=0.7,label='SW-2L')
        if c==0:
            ax.legend(fontsize=24)
    ax.set_xlabel('Time step',fontsize=26)
    ax.set_ylabel('LCC',fontsize=26)
    ax.tick_params(axis='both',labelsize=24)

    ax = axes[1,1]
    for c in range(C):
        ax.plot(LCC_SF[c,:],color=color_SF,alpha=0.7,label='SF-1L')
        ax.plot(LCC_on[c,:],color=color_on,alpha=0.7,label='SF-2L')
        if c==0:
            ax.legend(fontsize=24)
    ax.set_xlabel('Time step',fontsize=26)
    ax.set_ylabel('LCC',fontsize=26)
    ax.tick_params(axis='both',labelsize=24)

    ax = axes[0,2]
    value,counts = np.unique(N_components_WS,return_counts=True)
    ax.bar(value,counts,color=color_WS,label='SW-1L')
    value,counts = np.unique(N_components_off,return_counts=True)
    ax.bar(value,counts,color=color_off,label='SW-2L')
    ax.set_xlabel('Num. of components',fontsize=26)
    ax.set_ylabel('Count',fontsize=26)
    ax.tick_params(axis='both',labelsize=24)
    ax.legend(fontsize=24)

    ax = axes[1,2]
    value,counts = np.unique(N_components_SF,return_counts=True)
    ax.bar(value,counts,color=color_SF,label='SF-1L')
    value,counts = np.unique(N_components_on,return_counts=True)
    ax.bar(value,counts,color=color_on,label='SF-2L')
    ax.set_xlabel('Num. of components',fontsize=26)
    ax.set_ylabel('Count',fontsize=26)
    ax.tick_params(axis='both',labelsize=24)
    ax.legend(fontsize=24)
    
    plt.tight_layout()
    plt.savefig('Fig2.png')
    #plt.savefig('Fig2.pdf')
    plt.close()
    



    # Figure 3: final opinion-state distribution, polarization dynamics,
    # final polarization, layer contribution ratio (LCR), cross-pressure
    # intensity (CPI), and convergence-time ratio (CTR).
    # Input data are loaded from data_baseline/.
    ### Figure 3 ########################################################################################
    
    T = 50
    folder_name = 'data_baseline'

    Polar_SF = np.load(folder_name+'/Polar_SF.npy')
    Polar_WS = np.load(folder_name+'/Polar_WS.npy')
    Polar_DB = np.load(folder_name+'/Polar_DB.npy')

    StateFinal_SF = np.load(folder_name+'/StateFinal_SF.npy')
    StateFinal_WS = np.load(folder_name+'/StateFinal_WS.npy')
    StateFinal_DB = np.load(folder_name+'/StateFinal_DB.npy')
    Ext = np.zeros([3,2])
    Ext[0,0] = np.mean(StateFinal_WS==-1);Ext[0,1] = np.mean(StateFinal_WS==1)
    Ext[1,0] = np.mean(StateFinal_SF==-1);Ext[1,1] = np.mean(StateFinal_SF==1)
    Ext[2,0] = np.mean(StateFinal_DB==-1);Ext[2,1] = np.mean(StateFinal_DB==1)

    LCR_on = np.load(folder_name+'/LCR_on.npy')
    LCR_off = np.load(folder_name+'/LCR_off.npy')

    CPI_SF = np.load(folder_name+'/CPI_SF.npy')
    CPI_WS = np.load(folder_name+'/CPI_WS.npy')
    CPI_DB = np.load(folder_name+'/CPI_DB.npy')

    CTR_on = np.load(folder_name+'/CTR_on.npy')
    CTR_off = np.load(folder_name+'/CTR_off.npy')

    fig, axes = plt.subplots(2,3, figsize=(22, 10))

    ax = axes[0,0]
    width = 0.8/3
    ax.bar(np.array([-1,1])+(0-1)*width,Ext[0,:],width*0.8,color=color_WS,alpha=0.8,label='SW-1L')
    ax.bar(np.array([-1,1])+(1-1)*width,Ext[1,:],width*0.8,color=color_SF,alpha=0.8,label='SF-1L')
    ax.bar(np.array([-1,1])+(2-1)*width,Ext[2,:],width*0.8,color=color_DB,alpha=0.8,label='2L')
    ax.axhline(y=0.5,color='lightgray',linestyle='--',linewidth=4)
    ax.set_xticks([-1,0,1])
    ax.set_yticks([0,0.1,0.2,0.3,0.4,0.5])
    ax.set_ylim(0,0.54)
    ax.set_xlabel('State',fontsize=26)
    ax.set_ylabel('Frequency',fontsize=26)
    ax.tick_params(axis='both',labelsize=24)
    ax.legend(fontsize=24)

    ax = axes[0,1]
    ax.plot(range(T+1),Polar_WS.mean(axis=0),color=color_WS,linewidth=3,label='SW-1L')
    ax.plot(range(T+1),Polar_SF.mean(axis=0),color=color_SF,linewidth=3,label='SF-1L')
    ax.plot(range(T+1),Polar_DB.mean(axis=0),color=color_DB,linewidth=3,label='2L')
    ax.fill_between(range(T+1),Polar_SF.mean(axis=0)-Polar_SF.std(axis=0),Polar_SF.mean(axis=0)+Polar_SF.std(axis=0),color=color_SF,alpha=0.2)
    ax.fill_between(range(T+1),Polar_WS.mean(axis=0)-Polar_WS.std(axis=0),Polar_WS.mean(axis=0)+Polar_WS.std(axis=0),color=color_WS,alpha=0.2)
    ax.fill_between(range(T+1),Polar_DB.mean(axis=0)-Polar_DB.std(axis=0),Polar_DB.mean(axis=0)+Polar_DB.std(axis=0),color='k',alpha=0.2)
    ax.set_xticks([0,10,20,30,40,50])
    ax.set_yticks([0,0.2,0.4,0.6,0.8,1.0])
    ax.set_xlabel('Time step',fontsize=26)
    ax.set_ylabel('Polarization',fontsize=26)
    ax.tick_params(axis='both',labelsize=24)
    ax.legend(fontsize=24)

    ax = axes[0,2]
    # Each polarization boxplot group contains final values from 100 realizations.
    df = pd.DataFrame({'value':list(Polar_WS[:,-1])+list(Polar_SF[:,-1])+list(Polar_DB[:,-1]),
                       'group':['SW-1L']*100+['SF-1L']*100+['2L']*100})
    sns.boxplot(data=df,x='group',y='value',hue='group',width=0.4,boxprops=dict(alpha=0.8),ax=ax,
                palette={'SW-1L':color_WS,'SF-1L':color_SF,'2L':color_DB})
    ax.set_xlabel('')
    ax.set_ylabel('Final polarization',fontsize=26)
    ax.tick_params(axis='x',labelsize=26)
    ax.tick_params(axis='y',labelsize=24)

    ax = axes[1,0]
    ax.hist(LCR_off,color=color_off,bins=30,weights=np.ones(len(LCR_off))/len(LCR_off),alpha=0.5,label='SW')
    ax.hist(LCR_on,color=color_on,bins=30,weights=np.ones(len(LCR_on))/len(LCR_on),alpha=0.5,label='SF')
    ax.axvline(x=0.5,color='lightgray',linestyle='--',linewidth=4)
    ax.set_xlabel('Layer contribution ratio',fontsize=26)
    ax.set_ylabel('Frequency',fontsize=26)
    ax.tick_params(axis='both',labelsize=24)
    ax.legend(fontsize=24)

    ax = axes[1,1]

    # The CPI boxplots compare the node-level maximum CPI observations across systems.
    df = pd.DataFrame({'value':list(CPI_WS)+list(CPI_SF)+list(CPI_DB),
                       'group':['SW-1L']*len(CPI_WS)+['SF-1L']*len(CPI_SF)+['2L']*len(CPI_DB)})
    sns.boxplot(data=df,x='group',y='value',hue='group',width=0.4,boxprops=dict(alpha=0.8),ax=ax,
                palette={'SW-1L':color_WS,'SF-1L':color_SF,'2L':color_DB})
    ax.set_xlabel('')
    ax.set_ylabel('Cross-pressure intensity',fontsize=26)
    ax.set_yticks([0,0.2,0.4,0.6,0.8,1.0])
    ax.tick_params(axis='x',labelsize=26)
    ax.tick_params(axis='y',labelsize=24)

    ax = axes[1,2]
    # Apply the display-range filter used for the CTR histograms (values above 2.5 are omitted).
    CTR_on = [r for r in CTR_on if r<=2.5]
    CTR_off = [r for r in CTR_off if r<=2.5]
    ax.hist(CTR_on,bins=20,weights=np.ones(len(CTR_on))/len(CTR_on),color=color_on,alpha=0.5,label='SF')
    ax.hist(CTR_off,bins=20,weights=np.ones(len(CTR_off))/len(CTR_off),color=color_off,alpha=0.5,label='SW')
    ax.axvline(x=1,color='lightgray',linestyle='--',linewidth=4)
    ax.set_xticks([0,0.5,1,1.5,2,2.5])
    ax.set_xlabel('Convergence time ratio',fontsize=26)  
    ax.set_ylabel('Frequency',fontsize=26)
    ax.tick_params(axis='both',labelsize=24)
    ax.legend(fontsize=24,loc='upper right')
    
    plt.tight_layout()
    plt.savefig('Fig3.png')
    #plt.savefig('Fig3.pdf')
    plt.close()
    
    
    
    # Figure 4: sensitivity of structural and opinion-dynamics indicators to lambda.
    # Requires precomputed data_lam0.25/, data_lam0.5/, and data_lam0.75/ folders.
    ### Figure 4 ########################################################################################

    
    # The single-layer reference results are loaded from data_lam0.5 and repeated
    # across the three lambda positions; two-layer results are loaded separately.
    Lambda = [0.25,0.5,0.75]

    LCC_SF = np.load('data_lam0.5/LCC_SF.npy')
    LCC_WS = np.load('data_lam0.5/LCC_WS.npy')
    LCC_on_0 = np.load('data_lam0.25/LCC_on.npy')
    LCC_on_1 = np.load('data_lam0.5/LCC_on.npy')
    LCC_on_2 = np.load('data_lam0.75/LCC_on.npy')
    LCC_off_0 = np.load('data_lam0.25/LCC_off.npy')
    LCC_off_1 = np.load('data_lam0.5/LCC_off.npy')
    LCC_off_2 = np.load('data_lam0.75/LCC_off.npy')

    CDC_SF = np.load('data_lam0.5/CDC_SF.npy')
    CDC_WS = np.load('data_lam0.5/CDC_WS.npy')
    CDC_on_0 = np.load('data_lam0.25/CDC_on.npy')
    CDC_on_1 = np.load('data_lam0.5/CDC_on.npy')
    CDC_on_2 = np.load('data_lam0.75/CDC_on.npy')
    CDC_off_0 = np.load('data_lam0.25/CDC_off.npy')
    CDC_off_1 = np.load('data_lam0.5/CDC_off.npy')
    CDC_off_2 = np.load('data_lam0.75/CDC_off.npy')
    
    Polar_SF = np.load('data_lam0.5/Polar_SF.npy')
    Polar_WS = np.load('data_lam0.5/Polar_WS.npy')
    Polar_DB_0 = np.load('data_lam0.25/Polar_DB.npy')   
    Polar_DB_1 = np.load('data_lam0.5/Polar_DB.npy')
    Polar_DB_2 = np.load('data_lam0.75/Polar_DB.npy')

    
    fig, axes = plt.subplots(2,3, figsize=(22, 10))

    ###########################

    mean,low,high = mean_ci(LCC_WS)
    Mean_1L = np.array([mean]*3)
    Low_1L = np.array([low]*3)
    High_1L = np.array([high]*3)
    Err_1L = np.vstack([Mean_1L-Low_1L,High_1L-Mean_1L])

    mean0,low0,high0 = mean_ci(LCC_off_0)
    mean1,low1,high1 = mean_ci(LCC_off_1)
    mean2,low2,high2 = mean_ci(LCC_off_2)
    Mean_2L = np.array([mean0,mean1,mean2])
    Low_2L = np.array([low0,low1,low2])
    High_2L = np.array([high0,high1,high2])
    Err_2L = np.vstack([Mean_2L-Low_2L,High_2L-Mean_2L])

    ax = axes[0,0]
    ax.errorbar(Lambda,Mean_1L,yerr=Err_1L,label='SW-1L',capthick=4,ms=10,
                lw=4,elinewidth=4,fmt='-o',color=color_WS,capsize=10)
    ax.errorbar(Lambda,Mean_2L,yerr=Err_2L,label='SW-2L',capthick=4,ms=10,
                lw=4,elinewidth=4,fmt='-o',color=color_off,capsize=10)
    ax.set_xticks(Lambda)
    ax.set_xlabel(r'$\lambda$',fontsize=26)
    ax.set_ylabel('LCC',fontsize=26)
    ax.tick_params(axis='both',labelsize=24)
    ax.legend(fontsize=24)

    ###########################

    mean,low,high = mean_ci(CDC_WS)
    Mean_1L = np.array([mean]*3)
    Low_1L = np.array([low]*3)
    High_1L = np.array([high]*3)
    Err_1L = np.vstack([Mean_1L-Low_1L,High_1L-Mean_1L])

    mean0,low0,high0 = mean_ci(CDC_off_0)
    mean1,low1,high1 = mean_ci(CDC_off_1)
    mean2,low2,high2 = mean_ci(CDC_off_2)
    Mean_2L = np.array([mean0,mean1,mean2])
    Low_2L = np.array([low0,low1,low2])
    High_2L = np.array([high0,high1,high2])
    Err_2L = np.vstack([Mean_2L-Low_2L,High_2L-Mean_2L])

    ax = axes[1,0]
    ax.errorbar(Lambda,Mean_1L,yerr=Err_1L,label='SW-1L',capthick=4,ms=10,
                lw=4,elinewidth=4,fmt='-o',color=color_WS,capsize=10)
    ax.errorbar(Lambda,Mean_2L,yerr=Err_2L,label='SW-2L',capthick=4,ms=10,
                lw=4,elinewidth=4,fmt='-o',color=color_off,capsize=10)
    ax.set_xticks(Lambda)
    ax.set_xlabel(r'$\lambda$',fontsize=26)
    ax.set_ylabel('Cumu. disconnections',fontsize=26)
    ax.tick_params(axis='both',labelsize=24)
    ax.legend(fontsize=24)

    ###########################

    mean,low,high = mean_ci(LCC_SF)
    Mean_1L = np.array([mean]*3)
    Low_1L = np.array([low]*3)
    High_1L = np.array([high]*3)
    Err_1L = np.vstack([Mean_1L-Low_1L,High_1L-Mean_1L])

    mean0,low0,high0 = mean_ci(LCC_on_0)
    mean1,low1,high1 = mean_ci(LCC_on_1)
    mean2,low2,high2 = mean_ci(LCC_on_2)
    Mean_2L = np.array([mean0,mean1,mean2])
    Low_2L = np.array([low0,low1,low2])
    High_2L = np.array([high0,high1,high2])
    Err_2L = np.vstack([Mean_2L-Low_2L,High_2L-Mean_2L])

    ax = axes[0,1]
    ax.errorbar(Lambda,Mean_1L,yerr=Err_1L,label='SF-1L',capthick=4,ms=10,
                lw=4,elinewidth=4,fmt='-o',color=color_SF,capsize=10)
    ax.errorbar(Lambda,Mean_2L,yerr=Err_2L,label='SF-2L',capthick=4,ms=10,
                lw=4,elinewidth=4,fmt='-o',color=color_on,capsize=10)
    ax.set_xticks(Lambda)
    ax.set_xlabel(r'$\lambda$',fontsize=26)
    ax.set_ylabel('LCC',fontsize=26)
    ax.tick_params(axis='both',labelsize=24)
    ax.legend(fontsize=24)

    ###########################

    mean,low,high = mean_ci(CDC_SF)
    Mean_1L = np.array([mean]*3)
    Low_1L = np.array([low]*3)
    High_1L = np.array([high]*3)
    Err_1L = np.vstack([Mean_1L-Low_1L,High_1L-Mean_1L])

    mean0,low0,high0 = mean_ci(CDC_on_0)
    mean1,low1,high1 = mean_ci(CDC_on_1)
    mean2,low2,high2 = mean_ci(CDC_on_2)
    Mean_2L = np.array([mean0,mean1,mean2])
    Low_2L = np.array([low0,low1,low2])
    High_2L = np.array([high0,high1,high2])
    Err_2L = np.vstack([Mean_2L-Low_2L,High_2L-Mean_2L])

    ax = axes[1,1]
    ax.errorbar(Lambda,Mean_1L,yerr=Err_1L,label='SF-1L',capthick=4,ms=10,
                lw=4,elinewidth=4,fmt='-o',color=color_SF,capsize=10)
    ax.errorbar(Lambda,Mean_2L,yerr=Err_2L,label='SF-2L',capthick=4,ms=10,
                lw=4,elinewidth=4,fmt='-o',color=color_on,capsize=10)
    ax.set_xticks(Lambda)
    ax.set_xlabel(r'$\lambda$',fontsize=26)
    ax.set_ylabel('Cumu. disconnections',fontsize=26)
    ax.tick_params(axis='both',labelsize=24)
    ax.legend(fontsize=24)

    ###########################

    mean,low,high = mean_ci(Polar_WS)
    Mean_1L = np.array([mean]*3)
    Low_1L = np.array([low]*3)
    High_1L = np.array([high]*3)
    Err_1L = np.vstack([Mean_1L-Low_1L,High_1L-Mean_1L])

    mean0,low0,high0 = mean_ci(Polar_DB_0)
    mean1,low1,high1 = mean_ci(Polar_DB_1)
    mean2,low2,high2 = mean_ci(Polar_DB_2)
    Mean_2L = np.array([mean0,mean1,mean2])
    Low_2L = np.array([low0,low1,low2])
    High_2L = np.array([high0,high1,high2])
    Err_2L = np.vstack([Mean_2L-Low_2L,High_2L-Mean_2L])

    ax = axes[0,2]
    ax.errorbar(Lambda,Mean_1L,yerr=Err_1L,label='SW-1L',capthick=4,ms=10,
                lw=4,elinewidth=4,fmt='-o',color=color_WS,capsize=10)
    ax.errorbar(Lambda,Mean_2L,yerr=Err_2L,label='2L',capthick=4,ms=10,
                lw=4,elinewidth=4,fmt='-o',color=color_DB,capsize=10)
    ax.set_xticks(Lambda)
    ax.set_xlabel(r'$\lambda$',fontsize=26)
    ax.set_ylabel('Polarization',fontsize=26)
    ax.tick_params(axis='both',labelsize=24)
    ax.legend(fontsize=24)

    ###########################

    mean,low,high = mean_ci(Polar_SF)
    Mean_1L = np.array([mean]*3)
    Low_1L = np.array([low]*3)
    High_1L = np.array([high]*3)
    Err_1L = np.vstack([Mean_1L-Low_1L,High_1L-Mean_1L])

    mean0,low0,high0 = mean_ci(Polar_DB_0)
    mean1,low1,high1 = mean_ci(Polar_DB_1)
    mean2,low2,high2 = mean_ci(Polar_DB_2)
    Mean_2L = np.array([mean0,mean1,mean2])
    Low_2L = np.array([low0,low1,low2])
    High_2L = np.array([high0,high1,high2])
    Err_2L = np.vstack([Mean_2L-Low_2L,High_2L-Mean_2L])

    ax = axes[1,2]
    ax.errorbar(Lambda,Mean_1L,yerr=Err_1L,label='SF-1L',capthick=4,ms=10,
                lw=4,elinewidth=4,fmt='-o',color=color_SF,capsize=10)
    ax.errorbar(Lambda,Mean_2L,yerr=Err_2L,label='2L',capthick=4,ms=10,
                lw=4,elinewidth=4,fmt='-o',color=color_DB,capsize=10)
    ax.set_xticks(Lambda)
    ax.set_xlabel(r'$\lambda$',fontsize=26)
    ax.set_ylabel('Polarization',fontsize=26)
    ax.tick_params(axis='both',labelsize=24)
    ax.legend(fontsize=24)


    plt.tight_layout()
    plt.savefig('Fig4.png')
    #plt.savefig('Fig4.pdf')
    plt.close()
    
    

    # Figure 5: two-dimensional scan of the online and offline disconnection probabilities.
    # Requires 100 realization files in data_pscan/, with 50-by-50 arrays for each metric.
    ### Figure 5 ########################################################################################

    
    folder_name = 'data_pscan'

    # Plotting axes for the 50-point probability grid represented by the precomputed arrays.
    P_on = np.linspace(0.02,1,50)
    P_off = np.linspace(0.02,1,50)
    
    Polar = np.zeros([C,len(P_on),len(P_off)])
    LCC_on = np.zeros([C,len(P_on),len(P_off)])
    LCC_off = np.zeros([C,len(P_on),len(P_off)])
    Steps = np.zeros([C,len(P_on),len(P_off)])

    for c in range(C):
        Polar[c,:,:] = np.load(folder_name+'/Polar_{}.npy'.format(c))
        LCC_on[c,:,:] = np.load(folder_name+'/LCC_on_{}.npy'.format(c))
        LCC_off[c,:,:] = np.load(folder_name+'/LCC_off_{}.npy'.format(c))
        Steps[c,:,:] = np.load(folder_name+'/Steps_{}.npy'.format(c))
    Polar = Polar.mean(axis=0)
    LCC_on = LCC_on.mean(axis=0)
    LCC_off = LCC_off.mean(axis=0)
    Steps = Steps.mean(axis=0)


    fig, axes = plt.subplots(2,3, figsize=(22,12))

    ax = axes[0,0]
    sns.heatmap(Steps[::-1,:],cmap='Purples',xticklabels=False,yticklabels=False,ax=ax)
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=24)
    ax.set_xlabel(r'$p^{\mathrm{off}}$', fontsize=26)
    ax.set_ylabel(r'$p^{\mathrm{on}}$', fontsize=26)
    ax.set_title('Convergence Time',fontsize=26)
    ax.set_xticks([9.5,19.5,29.5,39.5,49.5])
    ax.set_xticklabels(['0.2','0.4','0.6','0.8','1.0',], fontsize=24)
    ax.set_yticks([40.5,30.5,20.5,10.5,0.5])
    ax.set_yticklabels(['0.2','0.4','0.6','0.8','1.0',], fontsize=24)

    ax = axes[0,1]
    sns.heatmap(LCC_off[::-1,:],cmap='GnBu',xticklabels=False,yticklabels=False,ax=ax)
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=24)
    ax.set_xlabel(r'$p^{\mathrm{off}}$', fontsize=26)
    ax.set_ylabel(r'$p^{\mathrm{on}}$', fontsize=26)
    ax.set_title('LCC(SW-2L)',fontsize=26)
    ax.set_xticks([9.5,19.5,29.5,39.5,49.5])
    ax.set_xticklabels(['0.2','0.4','0.6','0.8','1.0',], fontsize=24)
    ax.set_yticks([40.5,30.5,20.5,10.5,0.5])
    ax.set_yticklabels(['0.2','0.4','0.6','0.8','1.0',], fontsize=24)

    ax = axes[0,2]
    sns.heatmap(LCC_on[::-1,:],cmap='YlOrBr',xticklabels=False,yticklabels=False,ax=ax)
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=24)
    ax.set_xlabel(r'$p^{\mathrm{off}}$', fontsize=26)
    ax.set_ylabel(r'$p^{\mathrm{on}}$', fontsize=26)
    ax.set_title('LCC(SF-2L)',fontsize=26)
    ax.set_xticks([9.5,19.5,29.5,39.5,49.5])
    ax.set_xticklabels(['0.2','0.4','0.6','0.8','1.0',], fontsize=24)
    ax.set_yticks([40.5,30.5,20.5,10.5,0.5])
    ax.set_yticklabels(['0.2','0.4','0.6','0.8','1.0',], fontsize=24)

    ax = axes[1,0]
    sns.heatmap(Polar[::-1,:],cmap='Greens',xticklabels=False,yticklabels=False,ax=ax)
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=24)
    ax.set_xlabel(r'$p^{\mathrm{off}}$', fontsize=26)
    ax.set_ylabel(r'$p^{\mathrm{on}}$', fontsize=26)
    ax.set_title('Polarization',fontsize=26)
    ax.set_xticks([9.5,19.5,29.5,39.5,49.5])
    ax.set_xticklabels(['0.2','0.4','0.6','0.8','1.0',], fontsize=24)
    ax.set_yticks([40.5,30.5,20.5,10.5,0.5])
    ax.set_yticklabels(['0.2','0.4','0.6','0.8','1.0',], fontsize=24)

    ax = axes[1,1]
    ax.plot(P_off,LCC_off[0,:],linewidth=5,color=color_off,label='LCC(SW-2L)')
    ax.plot(P_off,LCC_on[0,:],linewidth=5,color=color_on,label='LCC(SF-2L)')
    ax.plot(P_off,Polar[0,:],linewidth=5,color=color_DB,label='Polarization')
    ax.set_xlabel(r'$p^{\mathrm{off}}$ ($p^{\mathrm{on}}=0.02$)', fontsize=26)
    ax.set_ylabel('Metric value', fontsize=26)
    ax.tick_params(axis='both',labelsize=24)
    ax.legend(fontsize=24)

    ax = axes[1,2]
    ax.plot(P_on,LCC_off[:,0],linewidth=5,color=color_off,label='LCC(SW-2L)')
    ax.plot(P_on,LCC_on[:,0],linewidth=5,color=color_on,label='LCC(SF-2L)')
    ax.plot(P_on,Polar[:,0],linewidth=5,color=color_DB,label='Polarization')
    ax.set_xlabel(r'$p^{\mathrm{on}}$ ($p^{\mathrm{off}}=0.02$)', fontsize=26)
    ax.set_ylabel('Metric value', fontsize=26)
    ax.tick_params(axis='both',labelsize=24)
    ax.legend(fontsize=24)

    plt.tight_layout()
    plt.savefig('Fig5.png')
    #plt.savefig('Fig5.pdf')
    plt.close()
    



    # Figure A1: robustness checks for random seed selection and uniform neighbor weighting.
    # Requires precomputed data_random_seed/ and data_uniform_weight/ folders.
    ### Figure A1 ########################################################################################
    
    T = 50
    fig, axes = plt.subplots(2,3, figsize=(22, 10))
    
    #######################################

    # First row: results obtained with random rather than degree-based seed selection.
    folder_name = 'data_random_seed'

    LCC_SF = np.load(folder_name+'/LCC_SF.npy')
    LCC_WS = np.load(folder_name+'/LCC_WS.npy')
    LCC_on = np.load(folder_name+'/LCC_on.npy')
    LCC_off = np.load(folder_name+'/LCC_off.npy')

    CDC_SF = np.load(folder_name+'/CDC_SF.npy')
    CDC_WS = np.load(folder_name+'/CDC_WS.npy')
    CDC_on = np.load(folder_name+'/CDC_on.npy')
    CDC_off = np.load(folder_name+'/CDC_off.npy')

    Polar_SF = np.load(folder_name+'/Polar_SF.npy')
    Polar_WS = np.load(folder_name+'/Polar_WS.npy')
    Polar_DB = np.load(folder_name+'/Polar_DB.npy')

    ax1 = axes[0,0]
    ax2 = ax1.twinx()
    ax1.plot(range(T+1),LCC_WS.mean(axis=0),color=color_WS,linewidth=3,label='SW-1L,LCC')
    ax1.plot(range(T+1),LCC_off.mean(axis=0),color=color_off,linewidth=3,label='SW-2L,LCC')
    ax1.set_xlabel('Time step',fontsize=26)
    ax1.set_ylabel('LCC',fontsize=26)
    ax1.tick_params(axis='both',labelsize=24)
    lines1,labels1 = ax1.get_legend_handles_labels()
    ax2.plot(range(T+1),CDC_WS.mean(axis=0),marker='d',linestyle='none',markerfacecolor='none',markeredgecolor=color_WS,markeredgewidth=2,label='SW-1L,CD')
    ax2.plot(range(T+1),CDC_off.mean(axis=0),marker='d',linestyle='none',markerfacecolor='none',markeredgecolor=color_off,markeredgewidth=2,label='SW-2L,CD')
    ax2.set_ylabel('Cumu. disconnections',fontsize=26)
    ax2.tick_params(axis='both',labelsize=24)
    lines2,labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines1+lines2,labels1+labels2,fontsize=20,loc='upper right',bbox_to_anchor=(1.0,0.57))

    ax1 = axes[0,1]
    ax2 = ax1.twinx()
    ax1.plot(range(T+1),LCC_SF.mean(axis=0),color=color_SF,linewidth=3,label='SF-1L,LCC')
    ax1.plot(range(T+1),LCC_on.mean(axis=0),color=color_on,linewidth=3,label='SF-2L,LCC')
    ax1.set_xlabel('Time step',fontsize=26)
    ax1.set_ylabel('LCC',fontsize=26)
    ax1.tick_params(axis='both',labelsize=24)
    lines1,labels1 = ax1.get_legend_handles_labels()
    ax2.plot(range(T+1),CDC_SF.mean(axis=0),marker='d',linestyle='none',markerfacecolor='none',markeredgecolor=color_SF,markeredgewidth=2,label='SF-1L,CD')
    ax2.plot(range(T+1),CDC_on.mean(axis=0),marker='d',linestyle='none',markerfacecolor='none',markeredgecolor=color_on,markeredgewidth=2,label='SF-2L,CD')
    ax2.set_ylabel('Cumu. disconnections',fontsize=26)
    ax2.tick_params(axis='both',labelsize=24)
    lines2,labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines1+lines2,labels1+labels2,fontsize=20,loc='upper right',bbox_to_anchor=(1.0,0.93))

    ax = axes[0,2]
    ax.plot(range(T+1),Polar_WS.mean(axis=0),color=color_WS,linewidth=3,label='SW-1L')
    ax.plot(range(T+1),Polar_SF.mean(axis=0),color=color_SF,linewidth=3,label='SF-1L')
    ax.plot(range(T+1),Polar_DB.mean(axis=0),color=color_DB,linewidth=3,label='2L')
    ax.fill_between(range(T+1),Polar_SF.mean(axis=0)-Polar_SF.std(axis=0),Polar_SF.mean(axis=0)+Polar_SF.std(axis=0),color=color_SF,alpha=0.2)
    ax.fill_between(range(T+1),Polar_WS.mean(axis=0)-Polar_WS.std(axis=0),Polar_WS.mean(axis=0)+Polar_WS.std(axis=0),color=color_WS,alpha=0.2)
    ax.fill_between(range(T+1),Polar_DB.mean(axis=0)-Polar_DB.std(axis=0),Polar_DB.mean(axis=0)+Polar_DB.std(axis=0),color='k',alpha=0.2)
    ax.set_xticks([0,10,20,30,40,50])
    ax.set_yticks([0,0.2,0.4,0.6,0.8,1.0])
    ax.set_xlabel('Time step',fontsize=26)
    ax.set_ylabel('Polarization',fontsize=26)
    ax.tick_params(axis='both',labelsize=24)
    ax.legend(fontsize=20)

    #######################################

    # Second row: results obtained with uniform rather than degree-based neighbor weights.
    folder_name = 'data_uniform_weight'

    LCC_SF = np.load(folder_name+'/LCC_SF.npy')
    LCC_WS = np.load(folder_name+'/LCC_WS.npy')
    LCC_on = np.load(folder_name+'/LCC_on.npy')
    LCC_off = np.load(folder_name+'/LCC_off.npy')

    CDC_SF = np.load(folder_name+'/CDC_SF.npy')
    CDC_WS = np.load(folder_name+'/CDC_WS.npy')
    CDC_on = np.load(folder_name+'/CDC_on.npy')
    CDC_off = np.load(folder_name+'/CDC_off.npy')

    Polar_SF = np.load(folder_name+'/Polar_SF.npy')
    Polar_WS = np.load(folder_name+'/Polar_WS.npy')
    Polar_DB = np.load(folder_name+'/Polar_DB.npy')

    ax1 = axes[1,0]
    ax2 = ax1.twinx()
    ax1.plot(range(T+1),LCC_WS.mean(axis=0),color=color_WS,linewidth=3,label='SW-1L,LCC')
    ax1.plot(range(T+1),LCC_off.mean(axis=0),color=color_off,linewidth=3,label='SW-2L,LCC')
    ax1.set_xlabel('Time step',fontsize=26)
    ax1.set_ylabel('LCC',fontsize=26)
    ax1.tick_params(axis='both',labelsize=24)
    lines1,labels1 = ax1.get_legend_handles_labels()
    ax2.plot(range(T+1),CDC_WS.mean(axis=0),marker='d',linestyle='none',markerfacecolor='none',markeredgecolor=color_WS,markeredgewidth=2,label='SW-1L,CD')
    ax2.plot(range(T+1),CDC_off.mean(axis=0),marker='d',linestyle='none',markerfacecolor='none',markeredgecolor=color_off,markeredgewidth=2,label='SW-2L,CD')
    ax2.set_ylabel('Cumu. disconnections',fontsize=26)
    ax2.tick_params(axis='both',labelsize=24)
    lines2,labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines1+lines2,labels1+labels2,fontsize=20,loc='upper right',bbox_to_anchor=(1.0,0.99))

    ax1 = axes[1,1]
    ax2 = ax1.twinx()
    ax1.plot(range(T+1),LCC_SF.mean(axis=0),color=color_SF,linewidth=3,label='SF-1L,LCC')
    ax1.plot(range(T+1),LCC_on.mean(axis=0),color=color_on,linewidth=3,label='SF-2L,LCC')
    ax1.set_xlabel('Time step',fontsize=26)
    ax1.set_ylabel('LCC',fontsize=26)
    ax1.tick_params(axis='both',labelsize=24)
    lines1,labels1 = ax1.get_legend_handles_labels()
    ax2.plot(range(T+1),CDC_SF.mean(axis=0),marker='d',linestyle='none',markerfacecolor='none',markeredgecolor=color_SF,markeredgewidth=2,label='SF-1L,CD')
    ax2.plot(range(T+1),CDC_on.mean(axis=0),marker='d',linestyle='none',markerfacecolor='none',markeredgecolor=color_on,markeredgewidth=2,label='SF-2L,CD')
    ax2.set_ylabel('Cumu. disconnections',fontsize=26)
    ax2.tick_params(axis='both',labelsize=24)
    lines2,labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines1+lines2,labels1+labels2,fontsize=20,loc='upper right',bbox_to_anchor=(1.0,0.87))

    ax = axes[1,2]
    ax.plot(range(T+1),Polar_WS.mean(axis=0),color=color_WS,linewidth=3,label='SW-1L')
    ax.plot(range(T+1),Polar_SF.mean(axis=0),color=color_SF,linewidth=3,label='SF-1L')
    ax.plot(range(T+1),Polar_DB.mean(axis=0),color=color_DB,linewidth=3,label='2L')
    ax.fill_between(range(T+1),Polar_SF.mean(axis=0)-Polar_SF.std(axis=0),Polar_SF.mean(axis=0)+Polar_SF.std(axis=0),color=color_SF,alpha=0.2)
    ax.fill_between(range(T+1),Polar_WS.mean(axis=0)-Polar_WS.std(axis=0),Polar_WS.mean(axis=0)+Polar_WS.std(axis=0),color=color_WS,alpha=0.2)
    ax.fill_between(range(T+1),Polar_DB.mean(axis=0)-Polar_DB.std(axis=0),Polar_DB.mean(axis=0)+Polar_DB.std(axis=0),color='k',alpha=0.2)
    ax.set_xticks([0,10,20,30,40,50])
    ax.set_yticks([0,0.2,0.4,0.6,0.8,1.0])
    ax.set_xlabel('Time step',fontsize=26)
    ax.set_ylabel('Polarization',fontsize=26)
    ax.tick_params(axis='both',labelsize=24)
    ax.legend(fontsize=20)


    plt.tight_layout()
    plt.savefig('FigA1.png')
    #plt.savefig('FigA1.pdf')
    plt.close()
    
