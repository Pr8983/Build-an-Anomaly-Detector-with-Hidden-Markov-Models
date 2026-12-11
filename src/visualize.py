from pathlib import Path
import matplotlib.pyplot as plt

def plot_results(frame, regions, output="outputs/anomaly_detection.png"):
    out=Path(output); out.parent.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(3,1,figsize=(15,9),sharex=True)
    for ax,sensor in zip(axes,["vibration","temperature","pressure"]):
        ax.plot(frame.timestamp,frame[sensor],lw=.8,label=sensor)
        for i,r in regions.iterrows():
            ax.axvspan(r.start,r.end,color="red",alpha=.22,
                       label="Detected anomaly" if i==0 else None)
        ax.set_ylabel(sensor.title()); ax.grid(alpha=.25); ax.legend(loc="upper right")
    axes[-1].set_xlabel("Time step")
    fig.suptitle("Gaussian HMM Sensor Anomaly Detection")
    fig.tight_layout(); fig.savefig(out,dpi=160,bbox_inches="tight"); plt.close(fig)
    return out
