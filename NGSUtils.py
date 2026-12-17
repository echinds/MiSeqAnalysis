import numpy as np
import SequenceUtils as ut
import re
from collections import Counter
import pickle
import pandas as pd
import seaborn as sns; sns.set_theme(style='white')
from sklearn.mixture import GaussianMixture
from tqdm import tqdm
import os

############################### GLOBAL VARIABLES ###############################
# The genetic code.  Includes unknown bases "N"
# Generator code for codon map written by Philip Romero, used with permission
CODE = {'AAA': 'K','AAC': 'N','AAG': 'K','AAT': 'N','ACA': 'T','ACC': 'T',
        'ACG': 'T','ACT': 'T','AGA': 'R','AGC': 'S','AGG': 'R','AGT': 'S',
        'ATA': 'I','ATC': 'I','ATG': 'M','ATT': 'I','CAA': 'Q','CAC': 'H',
        'CAG': 'Q','CAT': 'H','CCA': 'P','CCC': 'P','CCG': 'P','CCT': 'P',
        'CGA': 'R','CGC': 'R','CGG': 'R','CGT': 'R','CTA': 'L','CTC': 'L',
        'CTG': 'L','CTT': 'L','GAA': 'E','GAC': 'D','GAG': 'E','GAT': 'D',
        'GCA': 'A','GCC': 'A','GCG': 'A','GCT': 'A','GGA': 'G','GGC': 'G',
        'GGG': 'G','GGT': 'G','GTA': 'V','GTC': 'V','GTG': 'V','GTT': 'V',
        'TAA': '*','TAC': 'Y','TAG': '*','TAT': 'Y','TCA': 'S','TCC': 'S',
        'TCG': 'S','TCT': 'S','TGA': '*','TGC': 'C','TGG': 'W','TGT': 'C',
        'TTA': 'L','TTC': 'F','TTG': 'L','TTT': 'F',}
# for the 8 AAs where the third position doesn't matter, we can use codons that
# have an N in the third postion
degcode = dict((p1+p2+'N',CODE[p1+p2+'A']) for p1 in 'ACGT' for p2 in 'ACGT' if len(set([CODE[p1+p2+p3] for p3 in 'ACGT']))==1)
CODE.update(degcode)
# other codons that have N generate an unknown amino acid X
others = dict((p1+p2+p3,'X') for p1 in 'ACGTN' for p2 in 'ACGTN' for p3 in 'ACGTN' if p1+p2+p3 not in CODE)
CODE.update(others)

# the Illumina Qscore mapping - the higher the Qscore, the higher the confidence
# in a correct base call (P(error) = 10^(-Q/10))
QSCORE = dict((chr(i),i-33) for i in range(33,90))

# CHORISMATE MUTASE specific -- in the standard curve of known point variants off
# of the E. coli wild type, there are barcodes associated with each variant.
# Here we map the full expected amino acid sequence (excl. stop codons) to the
# known barcodes.
# These are hard-coded for now but maybe in the future it'd be worth not hardcoding it
BARCODES = {
    "TSENPLLALREKISALDEKLLALLAERRELAVEVGKAKLLSHRPVRDIDRERDLLERLITLGKAHHLDAHYITRLFQLIIEDSVLTQQALLQQH*":"CACC",
    "TSENPLLALREKISALDEKLLALLAERRELAVEVGKAKLLSHRPVRDIDRERDLLERLITLGKAHHLDAHYITRLFQLIIEDSILTQQALLQQH*":"GGTG",
    "TSENPLLALREKISALDEKLLALLAERRELAVEVGKAKLLSHRPVRDIDRERDLLERLITLGKAHHLDAHYITRLFQLIIEDSFLTQQALLQQH*":"ACAG",
    "TSENPLLALREKISALDEKLLALLAERRELAVEMGKAKLLSHRPVRDIDRERDLLERLITLGKAHHLDAHYITRLFQLIIEDSVLTQQALLQQH*":"ACCC",
    "TSENPLLALREKISALDEKLLALLAERRELAVEIGKAKLLSHRPVRDIDRERDLLERLITLGKAHHLDAHYITRLFQLIIEDSVLTQQALLQQH*":"TCCG",
    "TSENPLLALREKISALDEKLLALLAERRELAVECGKAKLLSHRPVRDIDRERDLLERLITLGKAHHLDAHYITRLFQLIIEDSVLTQQALLQQH*":"CGCA",
    "TSENPLLALREKISALDEKLLALLAEKRELAVEVGKAKLLSHRPVRDIDRERDLLERLITLGKAHHLDAHYITRLFQLIIEDSVLTQQALLQQH*":"GCGT",
    "TSENPLLALREKISALDEKLLALLAEARELAVEVGKAKLLSHRPVRDIDRERDLLERLITLGKAHHLDAHYITRLFQLIIEDSVLTQQALLQQH*":"TACA",
    "TSENPLLALKEKISALDEKLLALLAERRELAVEVGKAKLLSHRPVRDIDRERDLLERLITLGKAHHLDAHYITRLFQLIIEDSVLTQQALLQQH*":"GTTA",
    "TSENPLLALAEKISALDEKLLALLAERRELAVEVGKAKLLSHRPVRDIDRERDLLERLITLGKAHHLDAHYITRLFQLIIEDSVLTQQALLQQH*":"CGTA",
    "TSENPLLALREKISALDEKLLALLAERRELAVEVGKAKLLSHRPVRDIDRERDLLERLITLGKAHHLDAHYITRLFQLIIEDSVLTKQALLQQH*":"GCAA",
    "TSENPLLALREKISALDEKLLALLAERRELAVEVGKAKLLSHRPVRDIDRERDLLERLITLGKAHHLDAHYITRLFQLIIEDSVLTEQALLQQH*":"ATGC",
    "TSENPLLALREKISALDEKLLALLAERRELAVEVGKAKLLSHRPVRDIDRERDLLERLITLGKAHHLDAHYITRLFQLIIEDSVLTAQALLQQH*":"CTTA",
    "TSENPVLALREKISALDEKLLALLAERRELAVEVGKAKLLSHRPVRDIDRERDLLERLITLGKAHHLDAHYITRLFQLIIEDSVLTQQALLQQH*":"TGGA",
    "TSENPCLALREKISALDEKLLALLAERRELAVEVGKAKLLSHRPVRDIDRERDLLERLITLGKAHHLDAHYITRLFQLIIEDSVLTQQALLQQH*":"CCTG",
    "TSENPLLALREKISALDEKLLALLAERRELAVEVGKARLLSHRPVRDIDRERDLLERLITLGKAHHLDAHYITRLFQLIIEDSVLTQQALLQQH*":"CCTT",
    "TSENPLLALREKISALDEKLLALLAERRELAVEVGKAQLLSHRPVRDIDRERDLLERLITLGKAHHLDAHYITRLFQLIIEDSVLTQQALLQQH*":"CAAC",
    "TSENPLLALREKISALDEKLLALLAERRELAVEVGKANLLSHRPVRDIDRERDLLERLITLGKAHHLDAHYITRLFQLIIEDSVLTQQALLQQH*":"GTCA",
    "TSENPLLALREKISALDEKLLALLAERRELAVEVGKAALLSHRPVRDIDRERDLLERLITLGKAHHLDAHYITRLFQLIIEDSVLTQQALLQQH*":"CACA",
    "TSENPLLALREKISALDEKLLALLAERRELAVEVGKAKLLSHRPVRDIDRQRDLLERLITLGKAHHLDAHYITRLFQLIIEDSVLTQQALLQQH*":"GCTA",
    "TSENPLLALREKISALDEKLLALLAERRELAVEVGKAKLLSHRPVRDIDRDRDLLERLITLGKAHHLDAHYITRLFQLIIEDSVLTQQALLQQH*":"AACC",
    "TSENPLLALREKISALDEKLLALLAERRELAVEVGKAKLLSHRPVRDIDRARDLLERLITLGKAHHLDAHYITRLFQLIIEDSVLTQQALLQQH*":"TAAA",
    "TSENPLLALREKISALDEKLLALLAERRELTVEVGKAKLLSHRPVRDIDRERDLLERLITLGKAHHLDAHYITRLFQLIIEDSVLTQQALLQQH*":"CTCA",
    "TSENPLLALREKISALDEKLLALLAERRELSVEVGKAKLLSHRPVRDIDRERDLLERLITLGKAHHLDAHYITRLFQLIIEDSVLTQQALLQQH*":"CATA"
}

############################# READ PROCESSING FXNS #############################

"""
revComp

Given a nucleotide sequence, return the reverse complement nucleotide sequence.

Param: String seq - a sequence of characters ACTGN to determine the reverse
                    complement of

Returns: Reverse complement string of ACTGN characters corresponding to input
"""
def revComp(seq):
    ntCode = {"A":"T", "T":"A", "C":"G", "G":"C", "N":"N"}
    return "".join([ntCode[x] for x in seq[::-1]])

"""
readFastQ

Extract the nucleotide sequences from a provided FastQ file (usually, after
merging forward and reverse reads with FLASH).

Param: String file - relative or absolute file path to target FastQ file
Param: Int qCutoff (optional) - Q score under which nucleotides should be
                                 assigned as N (default 0; the less positional
                                 diversity in your library(s), the more sensitive
                                 analysis may be to this parameter)

Returns: List of nucleotide sequences corresponding to each read in the FastQ
"""
def readFastQ(file, qCutoff=0):
    ntSeqs = [] # to store extracted sequences
    k, num = 0, 0
    qLine = False # if quality score starts with '@', need this to avoid skipping read
    with tqdm(total=os.path.getsize(file)) as pBar:
        with open(file, 'r') as read:
            for fullLine in read:
                pBar.update(len(fullLine)) # update progress bar
                line = fullLine.strip()
                if line[0]=='@' and not qLine: #FASTQ entry starts with an @
                    k=0
                else:
                    k+=1
                if k==1: # the second line in the entry is the sequence
                    seq = line
                elif k==2:
                    qLine = True #next line is Q scores
                elif k==3: # the fourth line in the entry is the Q score
                    qs = [QSCORE[q] for q in line]
                    # Q score cutoff: any base witgh a Q score less than (30) is changed to N
                    ntSeq = ''.join([seq[i] if qs[i]>qCutoff else 'N' for i in range(len(seq))])
                    ntSeqs.append(ntSeq)
                    num += 1
                    qLine = False
    return ntSeqs

"""
trimAndTranslate

Given a set of nucleotide sequences, trim to the region between provided
(expected) subsequences (e.g., restriction enzyme binding sites), and translate
into an amino acid sequence. Checks for barcodes on subset of sequences, if
specified. Any sequence without a barcode will be returned in a separate list.
Sequences for which a barcode is expected that does not match the read barcode
will be completely excluded from the returned list.

Param: List of Strings ntSeqs - list of individual nucleotide sequence reads
Param: Dictionary String -> String bcDict - map between amino acid sequences and
                                            barcodes (can be empty)
Param: String trimAtFwd - common sequence shared between all reads that is a
                          fixed distance prior to translated region
Param: String trimAtRev - common sequence shared between all reads that is a
                          fixed distance after the translated region (assumed to
                          either follow a stop codon or correspond to the DNA
                          immediately following where the library is inserted).
                          Barcode is also assumed to immediately precede this
                          sequence
Param: Bool reverse - if true, convert nucleotide sequences to reverse complement
                      prior to trimming and translating
Param: Int transInit - how many bases after the forward trimming region to find
                       the first position of the first codon to translate
Param: Bool returnTrim - if true, return the nucleotide sequence (trimmed to the
                       translated region) along with the translated protein sequence

Returns: AllProts - list of all reads (as amino acid sequences) that were trimmed
                    to the common regions successfully but lacked a barcode (and
                    for which no barcode was expected)
         bcProts - list of all reads (as amino acid sequences) that were trimmed
                   to the common regions successfully and had a barcode that
                   matched the expected one
"""
def trimAndTranslate(ntSeqs, bcDict, trimAtFwd = "CATATG",
                     trimAtRev = "CTCGAG", reverse=False, transInit=0,
                     returnTrim = False):
    allProts = [] # output for non-barcoded reads
    bcProts = [] # output for barcoded reads with the expected barcode
    trimmedSeqs = 0 # number of successfully trimmed reads, pre-mapping
    for num in tqdm(range(len(ntSeqs))):
        seq = ntSeqs[num]
        curr = revComp(seq) if reverse else seq
        # use regular expressions to perform the trimming.
        # will find the first occurrence of the Fwd and Rev common seqs
        c = re.search('(?<=%s).*%s'%(trimAtFwd, trimAtRev), curr)
        # want to get to the LAST occurence of the Fwd common seq, so iterate
        # until it no longer occurs.
        while c and c[0].count(trimAtFwd) > 0:
            c = re.search('(?<=%s).*'%trimAtFwd, c[0])
        if c: # only process if the sequence was successfully trimmed
            trimmedSeqs += 1
            prot = "".join([CODE[c[0][i:i+3]] if len(c[0][i:i+3])==3 else 'X' for i in range(transInit, len(c[0])-len(trimAtRev), 3)])
            if '*' in prot: # cut to first start codon, if it exists
                # Note: stop codons should be in all libraries I've designed
                # except for the natural CMs that Bill made
                prot = prot[:prot.index('*')+1]
            # Map to barcode dict or non-barcode dict
            if prot in bcDict:
                target = BARCODES[prot]
                barcode = c[0][-1*(len(trimAtRev)+len(target)):-1*len(trimAtRev)]
                # only keep the read if the barcode is correct
                if target == barcode:
                    if returnTrim:
                        bcProts.append((prot, c[0][transInit:transInit + 3*len(prot)]))
                    else:
                        bcProts.append(prot)
            else:
                if returnTrim:
                    allProts.append((prot, c[0][transInit:transInit + 3*len(prot)]))
                else:
                    allProts.append(prot)
    print("%d out of %d sequences successfully trimmed; %d with correct barcodes" % (trimmedSeqs, len(ntSeqs), len(bcProts)))
    return allProts, bcProts

"""
seqSet

Given a fasta file, create a dictionary mapping from amino acid sequence to
the header associated with that sequence (assume unique)

Param: String fasta - absolute or relative file path to fasta file with sequences
                      of interest
Param: Bool stop - if true, append a stop codon onto the end of the sequence
                   (to ensure the sequence terminates when expected when reads
                    are run through trimAndTranslate)
Param: Bool keepGaps - if true, do not remove gaps when reading the fasta file

Returns: Dict(String => String) with amino acid sequences as keys and the
         corresponding headers as the values
"""
def seqSet(fasta, stop=True, keepGaps = False):
    seqs = []
    headers = []
    currSeq = ""
    with open(fasta, "r") as inf:
        for line in inf:
            if line.strip()[0] == ">":
                headers.append(line.strip()[1:])
                if len(currSeq)>0:
                    currStr = "".join([x for x in currSeq if (keepGaps or x!='-')])
                    if stop:
                        currStr = "%s*"%currStr
                    seqs.append(currStr)
                currSeq = ""
            else:
                currSeq += line.strip()
        currStr = "".join([x for x in currSeq if (keepGaps or x!='-')])
        if stop:
            currStr = "%s*"%currStr
        seqs.append(currStr)
    assert len(seqs)==len(headers), "Mismatch between sequence and header count"
    return dict(zip(seqs, headers))

"""
getCounts

Fully process a provided FastQ file into a dictionary of read counts corresponding
to target library(s) of expected sequences with and without barcodes.

Param: String fastqFile - absolute or relative file path to fastq file with
                          sequences of interest
Param: String bcDict - dictionary of amino acid sequences to headers/identifiers
                       that should be checked against barcodes (defined in this
                       file... hardcoding is not ideal but fine for now)
Param: String fullDict - dictionary of amino acid sequences to headers/identifiers
                        that don't need to be checked against barcodes (can include
                        bcDict because bcDict will be prioritized)
Param: Int qCutoff - Q score under which nucleotides should be
                    assigned as N (default 0; the less positional
                    diversity in your library(s), the more sensitive
                    analysis may be to this parameter)
Param: String trimAtFwd - common sequence shared between all reads that is a
                          fixed distance prior to translated region
Param: String trimAtRev - common sequence shared between all reads that is a
                          fixed distance after the translated region (assumed to
                          either follow a stop codon or correspond to the DNA
                          immediately following where the library is inserted).
                          Barcode is also assumed to immediately precede this
                          sequence
Param: Bool reverse - if true, convert nucleotide sequences to reverse complement
                      prior to trimming and translating
Param: Int transInit - how many bases after the forward trimming region to find
                       the first position of the first codon to translate

Returns: totDict - dictionary mapping interpretable (unique) sequence headers
                   to observed counts in provided FastQ file (no barcodes)
         bcDict - dictionary mapping interpretable (unique) sequence headers
                  to observed counts with correct barcodes
"""
def getCounts(fastqFile, bcDict, fullDict, qCutoff=0, trimAtFwd = "CATATG",
               trimAtRev = "CTCGAG", reverse=False, transInit=0):
    print("Reading FASTQ")
    ntSeqs = readFastQ(fastqFile, qCutoff=qCutoff)
    print("Trimming + Translating")
    allProts, bcProts = trimAndTranslate(ntSeqs, bcDict, trimAtFwd, trimAtRev, reverse, transInit)
    bcCountsTemp = Counter(bcProts)
    bcCounts = {}
    for k, v in bcDict.items():
        if k in bcCountsTemp:
            bcCounts[v] = bcCountsTemp[k]
        else:
            bcCounts[v] = 0
    totCounts = {}
    totCountsTemp = Counter(allProts)
    for k, v in fullDict.items():
        if k in totCountsTemp:
            totCounts[v] = totCountsTemp[k]
        else:
            totCounts[v] = 0
    print("Overall Mapped Reads: %d out of %d"%(sum(totCounts.values()) + sum(bcCounts.values()),
                                        sum(bcCountsTemp.values()) + sum(totCountsTemp.values()) ))
    print("Overall Covered sequences: %d out of %d"%(len([n for n in totCounts.values() if n!=0]) +\
                                             len([n for n in bcCounts.values() if n!=0]),
                                             len(totCounts.values()) + len(bcCounts.values())))
    return totCounts, bcCounts

############################### SUMMARY ANALYSIS ###############################

"""
printCountSummary

Determine some summary statistics of sequencing reads mapping to target libraries,
grouped by population.

Param: Dict counts - dictionary mapping the population identifier (e.g.,
                     t0, tM9c, tM9cFY) to the dictionary of read counts for
                     that population
Param: List refDicts - list of dictionaries that map amino acid sequences to
                        their unique identifier (FASTA header), one dictionary
                        per sub-library (e.g. Naturals, v1 Designs, etc.)
Param: List labels - should be the same length as refDicts. Group name corresponding
                     to the collection of sequences specified by dictionary at
                     same index in refDicts (e.g. Naturals, v1 Designs, etc.)

Returns: None. For each population, prints the number of sequences with zero
         counts, as well as minimum, maximum, and median number of reads among
         the sequences with nonzero counts.
"""
def printCountSummary(counts, refDicts, labels):
    if type(refDicts) is dict: # just one
        refDicts = [refDicts,]
        labels = [labels,]
    for k, v1 in counts.items():
        print(k)
        for i, sdict in enumerate(refDicts):
            tot = len([v1[v] for v in sdict.values() if v in v1])
            minNonzero = min([v1[v] for v in sdict.values() if v in v1 and v1[v]!=0])
            maxNonzero = max([v1[v] for v in sdict.values() if v in v1 and v1[v]!=0])
            countZero = len([v1[v] for v in sdict.values() if v in v1 and v1[v]==0])
            medianNonzero = np.median([v1[v] for v in sdict.values() if v in v1 and v1[v]!=0])

            print("%s: %d zero counts out of %d, otherwise min %d, %d max, %.2f median"%(labels[i], countZero,
                                                                                         tot,
                                                                                         minNonzero,maxNonzero,
                                                                                         medianNonzero))
        print()

"""
printGroupSummary

Determine some summary statistics of sequencing reads mapping to target libraries,
grouped by library.

Param: Dict counts - dictionary mapping the population identifier (e.g.,
                     t0, tM9c, tM9cFY) to the dictionary of read counts for
                     that population
Param: List refGroups - Group name(s) corresponding to the common identifier
                     for specific sub-libraries (e.g. Natural, Model 1, etc.)
Param: Dict protDict - dictionary that maps amino acid seuqence to their unique
                     identifier (FASTA header) for which the sequences
                     corresponding to the target groups in refGroups are a subset
Param: Dict groupDict - dictionary that maps unique sequence identifiers
                     identifier (FASTA header) to the target groups in refGroups

Returns: None. For each group specified in refGroups, prints the median reads
         for sequences in the group, as well as how many sequences have at least
         one read and and least ten reads.
"""
def printGroupSummary(counts, refGroups, protDict, groupDict):
    protDict = dict((v,k) for k,v in protDict.items())
    if type(refGroups) is str: # just one
        refGroups = [refGroups,]
    for sg in refGroups:
        print(sg)
        subCounts = {'tot':dict()}
        lengths = dict()
        ntTot = 0
        for k, v in counts.items():
            if k not in subCounts: subCounts[k] = dict()
            for k2, v2 in v.items():
                if (k2 in groupDict and groupDict[k2] == sg):
                    lengths[k2] = 3*len(protDict[k2])
                    if k2 not in subCounts['tot']:
                        subCounts['tot'][k2] = 0
                        ntTot += 1
                    if k2 not in subCounts[k]: subCounts[k][k2] = 0
                    subCounts[k][k2] += v2
                    subCounts['tot'][k2] += v2
        print("Number of seqs: %d" % ntTot)
        print("Median length: %.2f"%np.median(list(lengths.values())))
        print("Number of sequences with at least one read in any sample: %d (%.2f%%)"%\
              (len([v for v in subCounts['tot'].values() if v>=1]),
                100*len([v for v in subCounts['tot'].values() if v>=1])/ntTot))
        print("Median reads across all samples: %.2f"%np.median(list(subCounts['tot'].values())))
        print()
        for k in counts.keys():
            print("Number of sequences with at least one read in %s: %d (%.2f%%)"%(k,
                                                            len([v for v in subCounts[k].values() if v>=1]),
                                                            100*len([v for v in subCounts[k].values() if v>=1])/ntTot))
            print("Number of sequences with at least ten reads in %s: %d (%.2f%%)"%(k,
                                                            len([v for v in subCounts[k].values() if v>=10]),
                                                            100*len([v for v in subCounts[k].values() if v>=10])/ntTot))
            print("Median reads %s: %.2f"%(k, np.median(list(subCounts[k].values()))))
            print()
        print("-------------------------------------------------")

############################## EXTENDED ANALYSIS ###############################
"""
sigmoid

Generic sigmoid function (used for fitting).
Takes the form:
f(x) = b + { L / (1 + exp( -k * (x - x0))) }
"""
def sigmoid(x, L ,x0, k, b):
    fx = L / (1 + np.exp(-k*(x-x0))) + b
    return (fx)

"""
calcRelEnrError

Calculate the error in the relative enrichment calculation using error propogation
assuming count data is sampled from a Poisson distribution.

Param: Int wt0 - count of wild-type in the input (t=0) population
Param: Int wtF - count of wild-type in the final (t=24) population
Param: Int v0 - count of target variant in the input (t=0) population
Param: Int vF - count of target variant in the final (t=24) population

Returns: Error assosicated with the relative enrichment score for variant v
"""
def calcRelEnrError(wt0, wtF, v0, vF):
    Ewt0 = np.sqrt(wt0)
    EwtS = np.sqrt(wtF)
    Ev0 = np.sqrt(v0)
    EvS = np.sqrt(vF)

    Ewt = (wtF/wt0) * np.sqrt((Ewt0/wt0)**2 + (EwtS/wtF)**2)
    Ev = (vF/v0) * np.sqrt((Ev0/v0)**2 + (EvS/vF)**2)

    Evwt = (vF/v0)/(wtF/wt0) * np.sqrt((Ev/(vF/v0))**2 + (Ewt/(wtF/wt0))**2)

    return Evwt/((vF/v0)/(wtF/wt0))/np.log(10)

"""
calcRelEnr

Calculate relative enrichment and associated error for all variants across all
populations provided.

Param: Dict counts - dictionary mapping the population identifier (e.g.,
                     t0, tM9c, tM9cFY) to the dictionary of read counts for
                     that population
Param: String init - key in `counts` that corresponds to the initial (t=0) population
Param: String sel - key in `counts` that corresponds to the final (t=24) population
Param: String wtLabel - the unique identifier corresponding to the reference
                         or "wild-type" sequence
Param: Int minCount - the minimum number of counts acceptable in the input
                      population for which relative enrichment will be calculated,
                      prior to any addition of pseudocounts
Param: Float pc - the "pseudo-count" to add to each count, after filtering for
                  minCount. Help mitigate the consequences of drop-outs in
                  the post-selection population
"""
def calcRelEnr(counts, init='t0', sel='tM9c',
              wtLabel = 'Wild-type E. coli Chorismate Mutase (ecCM) L96_E97del|130000',
              minCount=10, pc=0):
    init = counts[init]
    sel = counts[sel]
    wtSel = np.log10((sel[wtLabel]+pc)/(init[wtLabel]+pc))
    enrichSel = dict()
    errorSel = dict()
    for k, v in init.items():
        if v > minCount:
            if sel[k]+pc > 0:
                enrichSel[k] = np.log10((sel[k]+pc)/(v+pc))-wtSel
                errorSel[k] = calcRelEnrError(init[wtLabel]+pc,
                                               sel[wtLabel]+pc,
                                               v+pc, sel[k]+pc)
    return enrichSel, errorSel

"""
makeMixtureModel

Fit a Gaussian mixture model based on distribution of provided data.

Param: Array data - data for which to make mixture model
Param: Int modes - how many Gaussian distributions to mix together (default 2)
Param: Int randstate - random seed for fitting procedure
Param: Bool verbose - if true, print information about the fit modes

Returns: scikit-learn GaussianMixture object of the fit mixture model
"""
def makeMixtureModel(data, modes=2, randstate=None, verbose=False):
    dataReshaped = np.array(data).reshape(-1,1)
    gm = GaussianMixture(n_components=modes,
                         random_state=randstate).fit(np.array(dataReshaped))
    if verbose:
        for ii in range(modes):
            print("Mode %d: Mean=%f | StDev=%f"%(gm.means_[ii],
                                                 np.sqrt(gm.covariances_[ii]))
                 )
    return gm

"""
Primary object to store count data and various calculations thereon
(e.g. relative enrichment, etc.)
"""
class CountData:
    def __init__(self, countFile, protDict, groupDict,
                 wtLabel = 'Wild-type E. coli Chorismate Mutase (ecCM) L96_E97del|130000',
                 nullLabel = 'ecCM NULL'):
        self.counts = countFile
        self.protDict = protDict
        self.groupDict = groupDict
        self.gmm = None
        self.gmmField = None
        self.wtName = wtLabel
        self.wtLabel = wtLabel
        self.nullLabel = nullLabel
        self.df = None
        if len(countFile) > 0:
            self.counts = pickle.load(open(countFile,"rb"))
            self.__init_df()

    def __init_df(self):
        dfData = []
        for seq, header in self.protDict.items():
            currSeq = [header, "".join([n for n in seq if n!='*']),
                       self.groupDict[header] if header in self.groupDict.keys() else np.nan]
            for k in sorted(self.counts.keys()):
                toAdd = self.counts[k][header] if header in self.counts[k] else 0
                currSeq.append(toAdd)
            dfData.append(currSeq)

        colNames = ["Name", "Sequence", "Group"]
        colNames.extend(["Counts, %s"%k for k in sorted(self.counts.keys())])

        self.df = pd.DataFrame(dfData, columns=colNames)
        self.df.set_index("Name", inplace=True)
        self.df.index.name = "Name"

    def addRelEnr(self, init = 't0', sel='tM9c', minCount = 10, pc = 1,
                  newLabel = "R.E.", dropMissing = True):
        enrichment, error = calcRelEnr(self.counts, init, sel,
                                       self.wtName, minCount, pc)
        enrichment = dict((k, enrichment[k]) for k in self.groupDict.keys() if k in enrichment)
        error = dict((k, error[k]) for k in self.groupDict.keys() if k in error)

        self.df[newLabel] = [enrichment[k] if k in enrichment else np.nan for k in self.df.index.tolist()]
        newLabel = "%s Err" % newLabel
        self.df[newLabel] = [error[k] if k in error else np.nan for k in self.df.index.tolist()]
        if dropMissing:
            self.df.dropna(subset = newLabel, inplace=True)

    def makeGMM(self, field = "R.E.", groups = set(), nModes = 2):

        if field not in self.df.columns:
            raise Exception("Field '%s' not in CountData object."%field)

        self.gmmField = field
        tmpDF = None
        if len(groups) > 0:
            tmpDF = self.df[self.df.Group.isin(groups)].copy()
            tmpDF = tmpDF.dropna(subset = field)
        else:
            tmpDF = self.df.dropna(subset = field)
        self.gmm = makeMixtureModel(tmpDF[field].tolist(), nModes)

    def addNorm(self, field = "R.E.", useCurrentMM = True,
                newLabel = "Norm R.E."):
        gmm = self.gmm
        if not useCurrentMM:
            gmm = makeMixtureModel(self.df.dropna()[field].tolist())

        minMean = gmm.means_.min()
        wtNormVal = self.df.loc[self.wtLabel][field] - minMean
        self.df[newLabel] = [ (val - minMean)/wtNormVal \
                              if not np.isnan(val) else val \
                              for val in self.df[field].tolist()]

    def addZScore(self, field = "NS R.E.", newLabel = "NS Z-Score"):
        gmm = makeMixtureModel(self.df.dropna()[field].tolist(), 1)
        gmMean, gmCov = gmm.means_[0][0], gmm.covariances_[0][0][0]
        self.df[newLabel] = [ (val - gmMean)/np.sqrt(gmCov) \
                              if not np.isnan(val) else val \
                              for val in self.df[field].tolist()]

    def addClassification(self, useThresh = False, thresholdSigma = 3,
                          newLabel = "Classification"):
        minMode = self.gmm.means_.argmin()
        if useThresh:
            mu = self.gmm.means_[minMode]
            stDev = np.sqrt(self.gmm.covariances_[minMode][0][0])
            threshold = mu + thresholdSigma * stDev
            self.df[newLabel] = self.df[self.gmmField].apply( \
                lambda x: "Functional" if x > threshold else "Nonfunctional")
        else:
            self.df[newLabel] = self.df[self.gmmField].apply( \
                lambda x: "Nonfunctional" if self.gmm.predict(
                                           np.array([x]).reshape(1,-1)
                                           )[0] == minMode \
                                          else "Functional")

    def addSims(self, algList,
                natAlg = "./protein_sequences/NaturalCM.fasta",
                newLabel = "SeqID"):

        if newLabel in self.df.columns:
            self.df.drop(columns=[newLabel], inplace=True)

        simDict = ut.processSeqSims(algList, natAlg)
        simDf = pd.DataFrame.from_dict(simDict, orient='index',
                                       columns=[newLabel])
        simDf.index.name = "Sequence"
        self.df = self.df.join(simDf, on="Sequence", how="left")

    def addGapSeqs(self, algList,
                newLabel = "Aligned Sequence"):

        if newLabel in self.df.columns:
            self.df.drop(columns=[newLabel], inplace=True)

        gapDict = dict()
        for f in algList:
            if f[-6:] == '.fasta':
                tmpMsa, _ = ut.readFasta(f)
                tmpMsaGap = ["".join([ut.NumtoAA[x] for x in s]) for s in tmpMsa]
                tmpMsa = ["".join([ut.NumtoAA[x] for x in s if x!=0]) for s in tmpMsa]
                gapDict.update(dict(zip(tmpMsa, tmpMsaGap)))
        gapDf = pd.DataFrame.from_dict(gapDict, orient='index',
                                       columns=[newLabel])
        gapDf.index.name = "Sequence"
        self.df = self.df.join(gapDf, on="Sequence", how="left")

    def addGenericFeature(self, newSeries, newLabel):
        self.df[newLabel] = newSeries
        self.df[newLabel].replace([np.inf, -np.inf], np.nan, inplace=True)

    def writeToCSV(self, fileName, exclude = {}):
        subdf = self.df.copy()
        subdf = subdf[~subdf['Group'].isin(exclude)]
        subdf.to_csv(fileName)

"""
makeDfCounts

Make a Pandas DataFrame object with relative enrichment data.
"""
def buildStandardCountData(countFile, protDict, groupDict, init='t0',
        sel='tM9c', nonsel='tM9cFY',
        wtLabel='Wild-type E. coli Chorismate Mutase (ecCM) L96_E97del|130000',
        minCount=10, pc=1, dropMissing = True,
        normGroup = set()):
    curr = CountData(countFile, protDict, groupDict, wtLabel)
    curr.addRelEnr(init=init, sel=sel, minCount=minCount, pc=pc,
                   dropMissing = dropMissing)
    curr.makeGMM(groups=normGroup)
    curr.addNorm()
    curr.addRelEnr(init=init, sel=nonsel, minCount=minCount, pc=pc,
                   newLabel="NS R.E.")
    curr.addZScore()
    return curr