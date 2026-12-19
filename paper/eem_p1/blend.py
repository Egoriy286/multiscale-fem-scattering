from hybrid import *
def hats(mesh,material,k,*,n_coarse,**kwargs):
 return ms.coarse_p1_prolongation(mesh,n_coarse),{}
if __name__=='__main__':
 ms.partition_of_unity=hats
 n=int(sys.argv[1])
 hybrid(n,.02,32,[8,12,16,20] if n==20 else [4,6,8],[20])
