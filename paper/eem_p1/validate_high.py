from blend import *
ang=np.arange(8)*np.pi/4
if __name__=='__main__':
 ms.partition_of_unity=hats
 if sys.argv[1]=='ablation':
  test(20,.02,32,[12],[6,20])
 else:
  h=float(sys.argv[1])
  hybrid(20,h,32 if h==.02 else 64,[12],[6,20],ang)
