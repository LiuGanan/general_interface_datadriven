C=======================================================================
C  ABAQUS/STANDARD UVARM FOR THE MEDD BILINEAR DAMAGE METRIC
C
C  This routine is output-only. Abaqus built-in cohesive damage and SDEG
C  continue to control the mechanical response.
C
C  Required model options for the cohesive material:
C    *USER OUTPUT VARIABLES
C    6
C
C  Packed COH2D4 traction-separation values from GETVRM('E'):
C    ARRAY(1) = normal nominal strain/separation
C    ARRAY(2) = tangential nominal strain/separation
C  The cohesive constitutive thickness must be 1.0.
C
C  UVARM1 = D_MEDD, irreversible unified damage for comparison
C  UVARM2 = current normalized separation lambda
C  UVARM3 = history-driving normalized separation lambda_max
C  UVARM4 = MEDD damage demand including history
C  UVARM5 = current normal separation
C  UVARM6 = current tangential separation
C
C  Embedded parameters:
C    Kn   = 200
C    Kt   = 200
C    Tmax = 5
C    Gc   = 0.4
C    damage_in_compression = 0
C=======================================================================
      SUBROUTINE UVARM(UVAR,DIRECT,T,TIME,DTIME,CMNAME,ORNAME,
     1 NUVARM,NOEL,NPT,LAYER,KSPT,KSTEP,KINC,NDI,NSHR,COORD,
     2 JMAC,JMATYP,MATLAYO,LACCFLA)
C
      INCLUDE 'ABA_PARAM.INC'
C
      CHARACTER*80 CMNAME,ORNAME
      CHARACTER*3 FLGRAY(15)
      DIMENSION UVAR(NUVARM),DIRECT(3,3),T(3,3),TIME(2)
      DIMENSION ARRAY(15),JARRAY(15),JMAC(*),JMATYP(*),COORD(*)
      DOUBLE PRECISION KNMEDD,KTMEDD,TMAXM,GCMEDD,INCOMP
      DOUBLE PRECISION ZERO,HALF,ONE,TINY
      DOUBLE PRECISION DN,DT,DNEFF,DOLD,DNEW,DREQ
      DOUBLE PRECISION DFN,DFT,LAMC,LAM,LAMOLD,LAMH,DENOM
      PARAMETER (KNMEDD=2.0000000000000000D+02)
      PARAMETER (KTMEDD=2.0000000000000000D+02)
      PARAMETER (TMAXM=5.0000000000000000D+00)
      PARAMETER (GCMEDD=4.0000000000000002D-01)
      PARAMETER (INCOMP=0.0000000000000000D+00)
      PARAMETER (ZERO=0.D0,HALF=0.5D0,ONE=1.D0)
      PARAMETER (TINY=1.D-14)
C
      DO I=1,15
         ARRAY(I)=ZERO
         JARRAY(I)=0
         FLGRAY(I)='N/A'
      END DO
C
      CALL GETVRM('E',ARRAY,JARRAY,FLGRAY,JRCD,JMAC,JMATYP,
     1 MATLAYO,LACCFLA)
C
C  For a traction-separation cohesive element with constitutive
C  thickness 1.0, nominal strain equals separation.
C
      DN=ARRAY(1)
      DT=ARRAY(2)
      DOLD=MAX(ZERO,MIN(ONE,UVAR(1)))
C
      DFN=2.D0*GCMEDD/TMAXM
      DFT=DFN*SQRT(KNMEDD/KTMEDD)
      LAMC=TMAXM/(KNMEDD*DFN)
C
      DNEFF=DN
      IF (INCOMP.LT.HALF) DNEFF=MAX(DN,ZERO)
      LAM=SQRT((DT/DFT)**2+(DNEFF/DFN)**2)
C
C  This reconstruction is algebraically identical to MEDD's
C  _cohesive_lambda_from_damage.
C
      DENOM=MAX(ONE-DOLD*(ONE-LAMC),TINY)
      LAMOLD=LAMC/DENOM
      IF (DOLD.GE.ONE-TINY) LAMOLD=ONE
      LAMH=MAX(LAM,LAMOLD)
C
      DREQ=ZERO
      IF (LAMH.GT.LAMC) THEN
         DREQ=(LAMH-LAMC)/(LAMH*(ONE-LAMC))
      END IF
      IF (LAMH.GE.ONE) DREQ=ONE
      DREQ=MAX(ZERO,MIN(ONE,DREQ))
      DNEW=MAX(DOLD,DREQ)
C
      UVAR(1)=DNEW
      IF (NUVARM.GE.2) UVAR(2)=LAM
      IF (NUVARM.GE.3) UVAR(3)=LAMH
      IF (NUVARM.GE.4) UVAR(4)=DREQ
      IF (NUVARM.GE.5) UVAR(5)=DN
      IF (NUVARM.GE.6) UVAR(6)=DT
C
      RETURN
      END
