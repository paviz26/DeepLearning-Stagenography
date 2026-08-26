import torch.nn.functional as F

def steganography_loss(cover, stego, secret, recovered, lambda_secret=1.0, lambda_cover=1.0):
    secret_loss = F.l1_loss(recovered, secret)
    cover_loss = F.mse_loss(stego, cover)
    total = lambda_secret * secret_loss + lambda_cover * cover_loss
    return total, secret_loss, cover_loss
