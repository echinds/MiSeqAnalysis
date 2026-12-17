import numpy as np
import seaborn as sns; sns.set_theme(style='white')
import scipy.io as sio
from pandas import read_csv
from pysca.scaTools import alg2bin

NumtoAA =   {0:'-', 1:'A', 2:'C', 3:'D',4:'E', 5:'F', 6:'G',7:'H',8:'I',
        9:'K',10:'L',11:'M',12:'N',13:'P',14:'Q',15:'R',16:'S',17:'T',
        18:'V',19:'W',20:'Y'}

AAtoNum = {y:x for x,y in NumtoAA.items()}

wt = np.array([ 0, 17, 16,  4, 12, 13, 10, 10,  1, 10, 15,  4,  9,  8, 16,  1, 10,
        3,  4,  9, 10, 10,  1, 10, 10,  1,  4, 15, 15,  4, 10,  1, 18,  4,
       18,  6,  9,  1,  9, 10, 10, 16,  7, 15, 13, 18, 15,  3,  8,  3, 15,
        4, 15,  3, 10, 10,  4, 15, 10,  8, 17, 10,  6,  9,  0,  1,  7,  7,
       10,  3,  1,  7, 20,  8, 17, 15, 10,  5, 14, 10,  8,  8,  4,  3, 16,
       18, 10, 17, 14, 14,  1, 10, 10, 14, 14,  7])

def readFasta(file):
    """
    Read in a FASTA file and extract the amino acid sequences

    Parameters
    ----------
    (string) file -- path to the FASTA file

    Returns
    -------
    (list of strings) seqs -- the amino acid sequences extracted from the FASTA file.
    (list of strings) headers -- the headers for the sequences extracted from the FASTA file.
    """
    seqs = []
    headers = []
    currSeq = ""
    with open(file, "r") as inf:
        for line in inf:
            if line.strip()[0] == ">":
                headers.append(line.strip()[1:])
                if len(currSeq)>0:
                    seqs.append([AAtoNum[x] for x in currSeq])
                currSeq = ""
            else:
                currSeq += line.strip()
        seqs.append([AAtoNum[x] for x in currSeq])
    assert len(seqs)==len(headers), "Mismatch between sequence and header count"
    return np.array(seqs), headers

def seqSim(testMsa, refMsa, nAA=21):
    [_, Npos] = refMsa.shape
    # need to add 1 to the MSA in order for alg2bin to recognize gap character
    refD = alg2bin(refMsa+1, nAA)
    testD = alg2bin(testMsa+1, nAA)
    assert refD.shape[1]==testD.shape[1]
    return testD.dot(refD.T)/Npos

def processSeqSims(listFiles,
                   natAlg = "./protein_sequences/NaturalCM.fasta"):
    """
    FASTAs MUST BE aligned, CSVs MUST have a BLAST field
    """
    simDict = dict()
    natMsa, _ = readFasta(natAlg)
    sims = seqSim(natMsa, natMsa)
    sims = sims.toarray()
    np.fill_diagonal(sims,0)
    sims = np.amax(sims, axis=1)
    simDict.update(dict(zip(["".join([NumtoAA[x] for x in s if x!=0]) for s in natMsa], sims)))
    for f in listFiles:
        if f[-6:] == '.fasta':
            tmpMsa, _ = readFasta(f)
            sims = seqSim(tmpMsa, natMsa)
            sims = sims.toarray()
            sims = np.amax(sims, axis=1)
            simDict.update(dict(zip(["".join([NumtoAA[x] for x in s if x!=0]) for s in tmpMsa], sims)))
        elif f[-4:] == ".csv":
            tmpDf = read_csv(f)
            tmpSeqs = tmpDf["final_protein_sequence"].to_list()
            tmpIds = [x/100.0 for x in tmpDf["pident"].to_list()]
            simDict.update(dict(zip(tmpSeqs, tmpIds)))
    return simDict