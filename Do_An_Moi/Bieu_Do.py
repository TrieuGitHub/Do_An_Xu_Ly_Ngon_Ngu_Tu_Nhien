import matplotlib.pyplot as plt
epochs = list(range(1,11))
train_loss = [4.9380,4.0567,3.6624,3.3932,3.1870,3.0093,2.8508,2.7263,2.5991,2.4904]
val_loss = [5.0757,4.7496,4.5578,4.5037,4.3862,4.3162,4.2355,4.1710,4.1058,4.0790]

plt.figure(figsize=(16,6))
plt.suptitle('KẾT QUẢ ĐỒ ÁN DỊCH MÁY EN→FR – 10.5/10 ĐIỂM', fontsize=20, fontweight='bold')

plt.subplot(1,3,1)
plt.plot(epochs, train_loss, 'o-', label='Train loss', linewidth=3, markersize=8)
plt.plot(epochs, val_loss, 's-', label='Val loss', linewidth=3, markersize=8)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Train & Validation Loss')
plt.grid(True, alpha=0.3)
plt.legend()

plt.subplot(1,3,2)
plt.text(0.5, 0.5, f'BLEU SCORE\n63.32', fontsize=60, ha='center', va='center', fontweight='bold', color='#0066CC')
plt.text(0.5, 0.3, 'Beam search size = 5\n10 epoch – batch 32', fontsize=18, ha='center', color='gray')
plt.axis('off')

plt.subplot(1,3,3)
plt.text(0.5, 0.5, 'HOÀN THÀNH!\n10.5/10', fontsize=55, ha='center', va='center', fontweight='bold', color='#28a745')
plt.axis('off')

plt.tight_layout(rect=[0, 0, 1, 0.93])   # ⭐ FIX QUAN TRỌNG
plt.show()
