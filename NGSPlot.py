import numpy as np
import NGSUtils as ngs
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr
from scipy.optimize import curve_fit
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from matplotlib.colors import LogNorm

"""
plotCounts

Plots and displays the distribution of counts associated with different libraries
in different populations.

Param: Dict counts - dictionary mapping the population identifier (e.g.,
                     t0, tM9c, tM9cFY) to the dictionary of read counts for
                     that population
Param: List refDicts - list of dictionaries that map amino acid sequences to
                        their unique identifier (FASTA header), one dictionary
                        per sub-library (e.g. Naturals, v1 Designs, etc.)
Param: List labels - should be the same length as refDicts. Group name corresponding
                     to the collection of sequences specified by dictionary at
                     same index in refDicts (e.g. Naturals, v1 Designs, etc.)
Param: 2-Tuple xlim - minimum and maximum x values
Param: Bool log - whether or not to plot histogram on the log-scale

Returns: None
"""
def plotCounts(counts, refDicts, labels, xlim=(10**(-0.2),10**(5.5)), log=True):
    if type(refDicts) is dict: # just one
        refDicts = [refDicts,]
        labels = [labels,]
    if log: xlim = (np.log10(xlim[0]), np.log10(xlim[1]))
    for i, sdict in enumerate(refDicts):
        fig, ax = plt.subplots(nrows=1,ncols=len(counts.keys()),
                               figsize=(4.3*len(counts.keys()),4))
        fig.suptitle(labels[i])
        kk = 0
        for k, v in counts.items():
            if log:
                ax[kk].hist(np.log10([v[v1] for v1 in sdict.values() if v[v1]!=0]),
                            bins=np.linspace(xlim[0], xlim[1], 50))
                ax[kk].set_xlabel("Log10 counts")
            else:
                ax[kk].hist([v[v1] for v1 in sdict.values() if v[v1]!=0],
                            bins=np.linspace(xlim[0], xlim[1], 50))
                ax[kk].set_xlabel("Counts")
            ax[kk].set_title(k)
            ax[kk].set_xlim(xlim)
            kk += 1
        plt.tight_layout()
        plt.show()
    return

def plotStandardCurve(countFile, stDict, init='t0', sel='tM9c',
            wtLabel='Wild-type E. coli Chorismate Mutase (ecCM) L96_E97del|130000',
            exclude={'ecCM NULL'}, minCount=10, savefig="", title="",
            fit=True, ylim=None):

    catDict = dict((v,
                    np.log10(float(v.split('|')[-1]))) for v in stDict.values() if v not in exclude)

    bcCounts = ngs.CountData(countFile, stDict, catDict, wtLabel = wtLabel)
    bcCounts.addRelEnr(init=init, sel=sel, minCount=minCount, pc=0)
    bcCounts.df = bcCounts.df[~bcCounts.df.index.isin(exclude)]

    plt.figure(figsize=(5,3.5))
    plt.errorbar(bcCounts.df['Group'], bcCounts.df['R.E.'],
                 bcCounts.df['R.E. Err'], color='tab:blue', ecolor='black',
                marker='o', markersize=5, markerfacecolor='tab:blue',
                linestyle='none', capsize=3, alpha=0.8, label='Data')
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    if fit:
        p0 = [1,3,1,-2.5] # this is an mandatory initial guess
        popt, _ = curve_fit(ngs.sigmoid, bcCounts.df['Group'].to_numpy(),
                               bcCounts.df['R.E.'].to_numpy(), p0, method='lm')
        ssr = np.sum((bcCounts.df['R.E.'].to_numpy() - \
                      ngs.sigmoid(bcCounts.df['Group'].to_numpy(), *popt))**2)
        sst = np.sum((bcCounts.df['R.E.'].to_numpy() - \
                      np.mean(bcCounts.df['R.E.'].to_numpy()))**2)
        r2 = 1 - ssr/sst

        x = np.linspace(0, 5, 1000)
        y = ngs.sigmoid(x, *popt)
        plt.plot(x,y,'r--', label='Sigmoid Fit, $R^2$=%.2f'%r2)

    plt.legend(fontsize=12)
    if len(title)==0:
        plt.title("%s\nStandard Curve"%sel, fontsize=16)
    else:
        plt.title("%s\nStandard Curve, %s"%(sel,title), fontsize=16)
    if ylim:
        plt.ylim(ylim)
    plt.ylabel('Relative Enrichment', fontsize=14)
    plt.xlabel('$\log_{10}(K_{cat}/K_m)$', fontsize=14)
    plt.setp(ax.get_xticklabels(), fontsize=14)
    plt.setp(ax.get_yticklabels(), fontsize=14)
    plt.tight_layout()

    if len(savefig)>0:
        plt.savefig(savefig, dpi=100, bbox_inches='tight')
    pass

def plotRelEnr(countData, group=None, reField = "R.E.", errField = None,
            thresholdSigma=None, plotGaussian=False, newGMM = 0,
            indModes=False, savefig="", title="", plotFull = False,
            labelWT = True, labelNull = True):
    df = countData.df.copy()
    df.dropna(subset=reField, inplace=True)
    data = df[reField].to_numpy().reshape(-1,1)
    error = np.zeros(len(data))
    if errField is not None:
        error = df[errField].to_numpy().reshape(-1,1)
    bins = np.linspace(df[reField].min(), df[reField].max(), 50)
    wtRelEnr = df.loc[countData.wtLabel][reField]
    nullEnr = None if countData.nullLabel not in df.index else df.loc[countData.nullLabel][reField]
    df.reset_index(inplace=True)
    plt.figure(figsize=(6.5 if plotFull else 5, 4))
    if group is not None:# and 'Group' in df.columns:
        if isinstance(group, str):
            group = set([group])
        data = df[df.Group.isin(group)][reField].to_numpy().reshape(-1,1)
        if errField is not None:
            error = df[df.Group.isin(group)][errField].to_numpy().reshape(-1,1)
        if not plotFull:
            ax = sns.histplot(data=df[df.Group.isin(group)],
                              stat="density", x=reField,
                              kde=False, color="tab:orange",
                              element="bars", bins=bins,
                              legend=False, alpha=0.25)
        else:
            fullRelEnr = df.copy()
            fullRelEnr['Group'] = ["Full Data"]*len(df)
            fullRelEnr = pd.concat((fullRelEnr, df[df.Group.isin(group)]))
            ax = sns.histplot(data=fullRelEnr, stat="density",
                              x=reField, kde=False,
                              palette="pastel", hue="Group", common_norm=False,
                              element="bars", bins = bins, legend=True)
            sns.move_legend(ax, (1.01, 0))
    else:
        ax = sns.histplot(data=df, stat="density",
             x=reField, kde=False,
             element="bars", bins = bins, legend=False,
             alpha=0.25)
    xmin, xmax = plt.xlim()
    ymin, ymax = plt.ylim()
    gm = countData.gmm
    if plotGaussian and (gm is None or newGMM > 0):
        gm = ngs.makeMixtureModel(data, modes=newGMM)
    if newGMM >= 0 and gm is not None:
        print("%d total seqs to plot."%data.size)
        minMode = gm.means_.argmin()
        minMu = gm.means_[minMode]
        minStd = np.sqrt(gm.covariances_[minMode][0][0])
        threshold = minMu + 3 * minStd
        thresProp = 0
        if thresholdSigma is not None:
            threshold = minMu + thresholdSigma * minStd
            thresProp = np.sum(data>threshold)/data.size
            print("Threshold (%.2f) proportion: %.2f (%d total)"%(threshold,
                                                                thresProp,
                                                                int(np.sum(data>threshold))))
            # Seqs below threshold but within error
            if errField is not None:
                print("Seqs within error of threshold (below threshold): %d" % (np.sum(data+error>threshold)-np.sum(data>threshold)))
                print("Seqs within error of threshold (above threshold): %d" % (np.sum(data>threshold)-np.sum(data-error>threshold)))
        else:
            predictions = gm.predict(data) != minMode
            testRE = np.array(data.min()).reshape(-1,1)
            while gm.predict(testRE)[0] == minMode:
                testRE += 0.01
            threshold = testRE[0,0]
            predictions = np.sum(predictions)
            thresProp = predictions / data.size
            print("MM assignment proportion (threshold approx %.2f): %.2f (%d total)"%(threshold,
                                                                thresProp,
                                                                int(predictions)))
        plt.plot([minMu,minMu],[ymin, ymax], 'k--')
        plt.plot([wtRelEnr, wtRelEnr],[ymin, ymax], 'k--')
        plt.plot([threshold, threshold], [ymin, ymax], 'g--')
        plt.text(threshold+(wtRelEnr-threshold)*0.25, ymin+(ymax-ymin)*0.25, 'p=%.2f'%thresProp, fontsize=16)
    # Plotting
    if plotGaussian:
        x = np.linspace(-10, 10, 1000)
        logprob = gm.score_samples(x.reshape(-1, 1))
        pdf = np.exp(logprob)
        # Compute PDF for each component
        ind = np.argsort(gm.means_.flatten())
        responsibilities = gm.predict_proba(x.reshape(-1, 1))
        pdfIndividual = responsibilities * pdf[:, np.newaxis]
        if indModes:
            for i in range(gm.means_.size):
                prob = sum(gm.predict(data)==int(ind[i]))/len(data)
                plt.plot(x, pdfIndividual[:,ind[i]], label='Component %d, mean %.4f, p=%.2f'%(i,
                                                                                              gm.means_[ind[i]],
                                                                                              prob),
                         linewidth=2, linestyle='dashed')
        else:
            plt.plot(x, pdfIndividual.sum(axis=1), 'r-', label="Gaussian mixture model")
        plt.xlim((xmin,xmax))
    if labelWT:
        plt.plot([wtRelEnr, wtRelEnr],[ymin, ymax], 'b--',)
        if reField == "1/Estimated Growth Rate, M9c":
            plt.plot([1/2.38, 1/2.38],[ymin, ymax], 'r--',
                     label = "WT growth rate,\nbatch")
            plt.legend(loc="upper right", fontsize=8)
    if labelNull and nullEnr is not None:
        plt.plot([nullEnr,nullEnr],[ymin, ymax], 'b--')
    plt.title(title, fontsize=16)
    plt.ylabel("Density", fontsize=14)
    plt.xlabel(reField, fontsize=14)
    ax = plt.gca()
    plt.setp(ax.get_xticklabels(), fontsize=14)
    plt.setp(ax.get_yticklabels(), fontsize=14)
    plt.tight_layout()
    if len(savefig)>0:
        plt.savefig(savefig, dpi=100, bbox_inches='tight')
    plt.show()
    return

def plotReplicates(countData1, countData2, groups=None, join="Name",
                   relEnrField = "R.E.", errField = "R.E. Err",
                   thresholdSigma=None,
                   savefig="", xlabel="", ylabel="", plotEq = True,
                   plotReg = True):
    df1 = countData1.df
    df2 = countData2.df
    subdf1 = df1.copy().dropna(subset = [relEnrField])
    subdf2 = df2.copy().dropna(subset = [relEnrField])
    if groups is not None:
        if type(groups) is list:
            subdf1 = df1[df1.Group.isin(groups)].copy().dropna(subset = [relEnrField])
            subdf2 = df2[df2.Group.isin(groups)].copy().dropna(subset = [relEnrField])
        else:
            subdf1 = df1[df1.Group == groups].copy().dropna(subset = [relEnrField])
            subdf2 = df2[df2.Group == groups].copy().dropna(subset = [relEnrField])
    if len(subdf1) == 0 or len(subdf2) == 0:
        print("No overlapping sequences in specified group.")
        return
    if relEnrField not in subdf1.columns or relEnrField not in subdf2.columns:
        print("Specified stat is not present in both sets of data.")
        return
    if subdf1.index.name != join:
        if join in subdf1.columns:
            subdf1 = subdf1.set_index(join)
        else:
            print("Cannot join on specified field.")
            return
    if subdf2.index.name != join:
        if join in subdf2.columns:
            subdf2 = subdf2.set_index(join)
        else:
            print("Cannot join on specified field.")
            return
    if errField is not None and errField not in subdf1.columns:
        subdf1[errField] = [0]*len(subdf1)
    if errField is not None and errField not in subdf2.columns:
        subdf2[errField] = [0]*len(subdf2)
    mergedDf = subdf1.join(subdf2, on=join, how='inner', lsuffix='_x', rsuffix='_y')
    reX = relEnrField + "_x"
    reY = relEnrField + "_y"
    tmpX = mergedDf[reX].to_numpy().reshape(-1,1)
    tmpY = mergedDf[reY].to_numpy().reshape(-1,1)
    reg = LinearRegression().fit(tmpX, tmpY)
    r2 = reg.score(tmpX, tmpY)
    r = pearsonr(tmpX.flatten(), tmpY.flatten())
    rho = spearmanr(tmpX.flatten(), tmpY.flatten())
    print("%d sequences to plot in common"%len(mergedDf))
    print(r, rho)
    plt.figure(figsize=(6,6))
    g = None
    a = None
    if errField is None:
        g = sns.jointplot(data=mergedDf, x=reX, y=reY, kind='hex', norm = LogNorm(), gridsize=40)
        a = g.ax_joint
        # make new ax object for the cbar
        cbar_ax = g.figure.add_axes([1, .1, .05, .4])  # x, y, width, height
        plt.colorbar(cax=cbar_ax, label = "Number of Variants")
    else:
        g = sns.jointplot(data=mergedDf, x=reX, y=reY, kind='scatter', color='k', marker='.', alpha=0.2)
        a = g.ax_joint
        errX = errField + "_x"
        errY = errField + "_y"
        a.errorbar(x=mergedDf[reX].to_numpy(), y=mergedDf[reY].to_numpy(),
               yerr=mergedDf[errY].to_numpy(), xerr=mergedDf[errX].to_numpy(),
                   marker='o', ms=0, color='k', linewidth=0,
                   elinewidth=0.1)
    xmin, xmax = a.get_xlim()
    ymin, ymax = a.get_ylim()
    gm1, gm2 = countData1.gmm, countData2.gmm
    if thresholdSigma is not None:
        if gm1 is None:
            countData1.makeGMM(relEnrField)
            gm1 = countData1.gmm
        if gm2 is None:
            countData2.makeGMM(relEnrField)
            gm2 = countData2.gmm
        minModeX = gm1.means_.argmin()
        minMuX = gm1.means_[minModeX]
        minStdX = np.sqrt(gm1.covariances_[minModeX][0][0])
        thresholdX  = minMuX + thresholdSigma * minStdX
        plt.plot([thresholdX, thresholdX], [-10, 10], 'b--')
        minModeY = gm2.means_.argmin()
        minMuY = gm2.means_[minModeY]
        minStdY = np.sqrt(gm2.covariances_[minModeY][0][0])
        thresholdY  = minMuY + thresholdSigma * minStdY
        plt.plot( [-10, 10], [thresholdY, thresholdY],'b--')
    if plotEq:
        a.axline([0,0],[1,1], color='g', ls='--',
             label='x=y')
    if plotReg:
        a.axline([0,0],[1.01, reg.predict([[1.01]])[0][0]], color='r', ls='--',
             label='%.2fx+%.2f,\n$r^2$=%.2f'%(reg.coef_[0][0], reg.intercept_[0], r2))
    a.set_xlabel(xlabel)
    a.set_ylabel(ylabel)
    if thresholdSigma is not None or plotEq or plotReg:
        a.set_xlim((xmin, xmax))
        a.set_ylim((ymin, ymax))
        if plotEq or plotReg:
            a.legend(loc='lower right')
    plt.tight_layout()
    if len(savefig)>0:
        plt.savefig(savefig, dpi=100, bbox_inches='tight')
    plt.show()
    return

def plotFeatureVsRe(countData, groups=None, natlabel = "Natural CM", funclabel = "Classification",
                     seqlabel = "SeqID", relabel = "R.E.", colorGroups = False,
                    plottype = "scatter", savefig = "", exclude = {"Standard Curve"},
                    plotThresh = False, gm = None, thresholdSigma = None,
                    colorskip = None):
    df = countData.df
    subdf = df.copy().dropna(subset = [seqlabel, relabel])
    subdf = subdf[~subdf['Group'].isin(exclude)]
    groupsDict = dict((v,k) for k, v in enumerate(subdf['Group'].unique()) if v not in exclude)
    if gm is None:
        gm = countData.gmm
    if groups is not None:
        subdf = subdf[subdf.Group.isin(groups)]
        groupsDict = dict((v,k) for k, v in enumerate(groups) if v not in exclude)
    else:
        groups = subdf['Group'].unique()
    subdf = subdf.sort_values(by='Group', key=lambda col: col.apply(lambda y: groupsDict[y]), ascending=False)
    subdfNat = pd.DataFrame()
    if natlabel not in groups:
        subdfNat = df[df.Group == natlabel].copy()
    if len(subdf) == 0:
        print("No seqs with specified groups.")
        return
    if plottype == "boxplot":
        plt.figure(figsize=(7,0.25*len(groups)))
        sns.boxplot(y="Group",x=seqlabel, hue=funclabel, data=subdf, orient="h")
        plt.legend(loc=(1.01, 0))
        plt.tight_layout()
        if len(savefig) > 0:
            plt.savefig(savefig, dpi=100, bbox_inches='tight')
        plt.show()
        return
    elif plottype == "scatter":
        plt.figure(figsize=(7,9))
        grid = sns.JointGrid(x=seqlabel, y=relabel, data=pd.concat([subdfNat, subdf]),
                             palette=sns.color_palette("tab10"))
        colors = list(sns.color_palette("tab10"))
        if colorskip is not None:
            for i in colorskip:
                colors.pop(i)
        if len(subdfNat) > 0:
            g = grid.plot_joint(sns.scatterplot, hue='Group', data=subdfNat, alpha=0.3,
                               legend=True, palette = colors)
            sns.histplot(data=subdfNat, x=seqlabel,
                         ax=g.ax_marg_x, legend=False, color = colors[0], stat='density', alpha=0.5)
            sns.histplot(data=subdfNat, y=relabel,
                         ax=g.ax_marg_y, legend=False, color=colors[0], stat='density', alpha=0.5)
            colors.append(colors[0])
            colors.pop(0)
        if not colorGroups:
            groups = ["Synthetic" if len(subdfNat) > 0 else "All Seqs"]
            subdf["Group"] = groups * len(subdf)
        for i, sg in enumerate(groups):
            g = grid.plot_joint(sns.scatterplot, hue='Group', data=subdf[subdf.Group == sg], alpha=0.8,
                               legend=colorGroups, palette = colors)
            sns.histplot(subdf[subdf.Group == sg], x=seqlabel,
                         ax=g.ax_marg_x, legend=False, color=colors[0], stat='density', alpha=0.5)
            sns.histplot(subdf[subdf.Group == sg], y=relabel,
                         ax=g.ax_marg_y, legend=False, color=colors[0], stat='density', alpha=0.5)
            colors.append(colors[0])
            colors.pop(0)
        if plotThresh and gm is not None and thresholdSigma is not None:
            plotXMin, plotXMax = subdf[seqlabel].min(), subdf[seqlabel].max()
            if len(subdfNat) > 0:
                plotXMin = min(plotXMin, subdfNat[seqlabel].min())
                plotXMax = max(plotXMax, subdfNat[seqlabel].max())
            xlims = g.ax_joint.get_xlim()
            minMode = gm.means_.argmin()
            minMu = gm.means_[minMode]
            minStd = np.sqrt(gm.covariances_[minMode][0][0])
            threshold  = minMu + thresholdSigma * minStd
            g.ax_joint.plot([plotXMin, plotXMax],
                            [threshold, threshold], 'k--', alpha=0.8)
            g.ax_joint.set_xlim(xlims)
        if colorGroups:
            g.ax_joint.legend(loc=(1.05, 1.01))
        plt.tight_layout()
        if len(savefig) > 0:
            plt.savefig(savefig, dpi=100, bbox_inches='tight')
        plt.show()
        return
